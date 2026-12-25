import { fastGuidedFilterRGB } from './filters';
import { clamp, cloneRGB, RGBBuffer, rgbToGray } from './utils';

/**
 * Pure-DSP portrait skin smoothing using the semantic skin mask and
 * Fast Guided Filter (paired with YuNet ONNX eye clarity when cached).
 */
export function portraitSkinSmoothDSP(
  img: RGBBuffer,
  skinMask: Float32Array | null,
  portraitSmooth: number
): { rgb: RGBBuffer; facesDetected: number } {
  if (portraitSmooth <= 0 || !skinMask) {
    return { rgb: cloneRGB(img), facesDetected: 0 };
  }
  const { w, h, data } = img;
  const n = w * h;
  let skinPixels = 0;
  for (let i = 0; i < n; i++) if (skinMask[i] > 0.35) skinPixels++;
  // Require meaningful skin coverage so non-portrait images stay untouched
  if (skinPixels / Math.max(1, n) < 0.04) {
    return { rgb: cloneRGB(img), facesDetected: 0 };
  }

  const gray = rgbToGray(img);
  const guide = new Float32Array(n);
  for (let i = 0; i < n; i++) guide[i] = gray.data[i] / 255.0;
  const smoothed = fastGuidedFilterRGB(guide, img, 8, 0.04, 4);
  const blendFactor = (portraitSmooth / 100.0) * 0.75;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const wt = clamp(skinMask[i] * blendFactor, 0, 0.75);
    const d = i * 3;
    out[d] = clamp(Math.round(wt * smoothed.data[d] + (1.0 - wt) * data[d]), 0, 255);
    out[d + 1] = clamp(Math.round(wt * smoothed.data[d + 1] + (1.0 - wt) * data[d + 1]), 0, 255);
    out[d + 2] = clamp(Math.round(wt * smoothed.data[d + 2] + (1.0 - wt) * data[d + 2]), 0, 255);
  }
  return { rgb: { w, h, data: out }, facesDetected: 0 };
}
