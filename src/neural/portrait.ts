import * as ort from 'onnxruntime-web/webgpu';
import { clamp, cloneRGB, gaussianBlurRGB, resizeRGB, RGBBuffer } from '../dsp/utils';
import { runSessionSerialized, runWithWebGPURecovery } from './engine';

export interface FaceDetection {
  x: number;
  y: number;
  w: number;
  h: number;
  score: number;
  rightEye: [number, number];
  leftEye: [number, number];
  nose: [number, number];
  rightMouth: [number, number];
  leftMouth: [number, number];
}

function iou(a: FaceDetection, b: FaceDetection): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const iw = Math.max(0, x2 - x1);
  const ih = Math.max(0, y2 - y1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

function nms(dets: FaceDetection[], iouThreshold: number): FaceDetection[] {
  dets.sort((a, b) => b.score - a.score);
  const keep: FaceDetection[] = [];
  for (const d of dets) {
    let suppressed = false;
    for (const k of keep) {
      if (iou(d, k) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) keep.push(d);
  }
  return keep;
}

/**
 * Runs OpenCV Zoo YuNet (face_detection_yunet_2023mar.onnx) in-browser via ONNX Runtime Web.
 * Uses a 640x640 top-left letterboxed BGR float32 tensor in [0, 255].
 */
export async function detectFacesYuNet(
  img: RGBBuffer,
  opts: {
    scoreThreshold?: number;
    nmsThreshold?: number;
    onProgress?: (stage: string, ratio: number) => void;
    shouldCancel?: () => boolean;
  } = {}
): Promise<FaceDetection[]> {
  if (opts.shouldCancel?.()) throw new Error('Cancelled');
  const scoreThresh = opts.scoreThreshold ?? 0.6;
  const nmsThresh = opts.nmsThreshold ?? 0.3;

  const inputSize = 640;
  const scale = Math.min(inputSize / img.w, inputSize / img.h);
  const rw = Math.max(1, Math.round(img.w * scale));
  const rh = Math.max(1, Math.round(img.h * scale));
  const resized = resizeRGB(img, rw, rh);

  const plane = inputSize * inputSize;
  const bgr = new Float32Array(3 * plane);
  for (let y = 0; y < rh; y++) {
    const sRow = y * rw;
    const dRow = y * inputSize;
    for (let x = 0; x < rw; x++) {
      const s = (sRow + x) * 3;
      const d = dRow + x;
      // OpenCV YuNet expects BGR channel order in [0, 255]
      bgr[d] = resized.data[s + 2];
      bgr[plane + d] = resized.data[s + 1];
      bgr[plane * 2 + d] = resized.data[s];
    }
  }

  const { result } = await runWithWebGPURecovery(
    'yunet',
    {
      onProgress: opts.onProgress,
      shouldCancel: opts.shouldCancel,
    },
    async (sess: ort.InferenceSession): Promise<FaceDetection[]> => {
      const inputName = sess.inputNames[0];
      const tensor = new ort.Tensor('float32', bgr, [1, 3, inputSize, inputSize]);
      try {
        return await runSessionSerialized(
          sess,
          { [inputName]: tensor },
          (outputs) => {
            const strides = [8, 16, 32];
            const invScale = 1.0 / scale;
            const candidates: FaceDetection[] = [];

            for (const stride of strides) {
              const clsT = outputs[`cls_${stride}`];
              const objT = outputs[`obj_${stride}`];
              const bboxT = outputs[`bbox_${stride}`];
              const kpsT = outputs[`kps_${stride}`];
              if (!clsT || !objT || !bboxT || !kpsT) continue;

              const cls = clsT.data as Float32Array;
              const obj = objT.data as Float32Array;
              const bbox = bboxT.data as Float32Array;
              const kps = kpsT.data as Float32Array;
              const cols = inputSize / stride;
              const rows = inputSize / stride;

              for (let r = 0; r < rows; r++) {
                for (let c = 0; c < cols; c++) {
                  const idx = r * cols + c;
                  const score = Math.sqrt(clamp(cls[idx], 0, 1) * clamp(obj[idx], 0, 1));
                  if (score < scoreThresh) continue;

                  const b = idx * 4;
                  const cx = (c + bbox[b]) * stride;
                  const cy = (r + bbox[b + 1]) * stride;
                  const bw = Math.exp(Math.min(bbox[b + 2], 6)) * stride;
                  const bh = Math.exp(Math.min(bbox[b + 3], 6)) * stride;

                  const k = idx * 10;
                  const pt = (offset: number): [number, number] => [
                    clamp((c + kps[k + offset]) * stride * invScale, 0, img.w - 1),
                    clamp((r + kps[k + offset + 1]) * stride * invScale, 0, img.h - 1),
                  ];

                  candidates.push({
                    x: clamp((cx - bw * 0.5) * invScale, 0, img.w - 1),
                    y: clamp((cy - bh * 0.5) * invScale, 0, img.h - 1),
                    w: clamp(bw * invScale, 1, img.w),
                    h: clamp(bh * invScale, 1, img.h),
                    score,
                    rightEye: pt(0),
                    leftEye: pt(2),
                    nose: pt(4),
                    rightMouth: pt(6),
                    leftMouth: pt(8),
                  });
                }
              }
            }

            return nms(candidates, nmsThresh);
          },
          {
            shouldCancel: opts.shouldCancel,
            timeoutMs: 30_000,
          }
        );
      } finally {
        try {
          tensor.dispose();
        } catch {
          // Ignore dispose errors on lost devices.
        }
      }
    }
  );
  return result;
}

/**
 * Applies localized halo-free unsharp enhancement around each detected YuNet eye landmark
 * to boost corneal catchlights and iris micro-contrast.
 */
export function enhanceEyeClarity(
  img: RGBBuffer,
  faces: FaceDetection[],
  eyeClarity: number
): RGBBuffer {
  const gain = eyeClarity - 1.0;
  if (gain <= 0.01 || faces.length === 0) {
    return cloneRGB(img);
  }

  const out = cloneRGB(img);
  const { w, h, data } = out;

  for (const face of faces) {
    const dxEye = face.leftEye[0] - face.rightEye[0];
    const dyEye = face.leftEye[1] - face.rightEye[1];
    const interOcular = Math.hypot(dxEye, dyEye);
    const radius = clamp(Math.round(interOcular * 0.22), 6, 48);
    const sigma = radius * 0.55;
    const invTwoSigSq = 1.0 / (2.0 * sigma * sigma);

    const eyes: [number, number][] = [face.rightEye, face.leftEye];
    for (const [ex, ey] of eyes) {
      const x0 = Math.max(0, Math.floor(ex - radius));
      const y0 = Math.max(0, Math.floor(ey - radius));
      const x1 = Math.min(w - 1, Math.ceil(ex + radius));
      const y1 = Math.min(h - 1, Math.ceil(ey + radius));
      const pw = x1 - x0 + 1;
      const ph = y1 - y0 + 1;
      if (pw < 3 || ph < 3) continue;

      const patch = new Float32Array(pw * ph * 3);
      for (let py = 0; py < ph; py++) {
        for (let px = 0; px < pw; px++) {
          const s = ((y0 + py) * w + (x0 + px)) * 3;
          const d = (py * pw + px) * 3;
          patch[d] = data[s];
          patch[d + 1] = data[s + 1];
          patch[d + 2] = data[s + 2];
        }
      }

      const blurred = gaussianBlurRGB({ w: pw, h: ph, data: patch }, 5, 1.15);

      for (let py = 0; py < ph; py++) {
        const dy = y0 + py - ey;
        for (let px = 0; px < pw; px++) {
          const dx = x0 + px - ex;
          const distSq = dx * dx + dy * dy;
          if (distSq > radius * radius) continue;
          const mask = Math.exp(-distSq * invTwoSigSq) * gain * 1.15;
          const p = (py * pw + px) * 3;
          const d = ((y0 + py) * w + (x0 + px)) * 3;
          data[d] = clamp(data[d] + (patch[p] - blurred.data[p]) * mask, 0, 255);
          data[d + 1] = clamp(data[d + 1] + (patch[p + 1] - blurred.data[p + 1]) * mask, 0, 255);
          data[d + 2] = clamp(data[d + 2] + (patch[p + 2] - blurred.data[p + 2]) * mask, 0, 255);
        }
      }
    }
  }

  return out;
}
