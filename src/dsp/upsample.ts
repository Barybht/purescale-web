import {
  clamp,
  cloneRGB,
  gaussianBlurRGB,
  resizeGrayLinear,
  resizeRGBLanczos4,
  RGBBuffer,
  rgbToGray,
  sobelGray,
} from './utils';

/**
 * Edge-Adaptive Spatial Upsampling (EASU):
 * Lanczos-4 sinc reconstruction followed by a Sobel-gradient-coherence-gated
 * tangent smoothing pass matching purescale/dsp/upsample.py.
 */
export function edgeAdaptiveUpsample(img: RGBBuffer, scale = 2.0): RGBBuffer {
  if (Math.abs(scale - 1.0) < 1e-6) return cloneRGB(img);
  const targetW = Math.max(1, Math.round(img.w * scale));
  const targetH = Math.max(1, Math.round(img.h * scale));

  const lanczos = resizeRGBLanczos4(img, targetW, targetH);
  const gray = rgbToGray(img);
  const { gx, gy } = sobelGray(gray.data, img.w, img.h);
  const mag = new Float32Array(img.w * img.h);
  for (let i = 0; i < mag.length; i++) {
    mag[i] = Math.sqrt(gx[i] * gx[i] + gy[i] * gy[i]);
  }
  const magUp = resizeGrayLinear({ w: img.w, h: img.h, data: mag }, targetW, targetH).data;

  let anyActive = false;
  const coh = new Float32Array(targetW * targetH);
  for (let i = 0; i < coh.length; i++) {
    const c = clamp((magUp[i] - 20.0) / 40.0, 0, 1);
    coh[i] = c;
    if (c > 0.01) anyActive = true;
  }

  if (!anyActive) return lanczos;

  const blurred = gaussianBlurRGB(lanczos, 3, 0.5);
  const out = new Float32Array(lanczos.data.length);
  for (let i = 0; i < coh.length; i++) {
    const wt = 0.25 * coh[i];
    const d = i * 3;
    out[d] = clamp(Math.round((1.0 - wt) * lanczos.data[d] + wt * blurred.data[d]), 0, 255);
    out[d + 1] = clamp(Math.round((1.0 - wt) * lanczos.data[d + 1] + wt * blurred.data[d + 1]), 0, 255);
    out[d + 2] = clamp(Math.round((1.0 - wt) * lanczos.data[d + 2] + wt * blurred.data[d + 2]), 0, 255);
  }
  return { w: targetW, h: targetH, data: out };
}
