import { fastGuidedFilterGray } from './filters';
import {
  clamp,
  cloneRGB,
  erodeGray,
  resizeGrayLinear,
  resizeRGB,
  RGBBuffer,
  rgbToGray,
} from './utils';

function computeDarkChannel(rgbNorm: Float32Array, w: number, h: number, radius: number): Float32Array {
  const n = w * h;
  const minCh = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    minCh[i] = Math.min(rgbNorm[s], rgbNorm[s + 1], rgbNorm[s + 2]);
  }
  return erodeGray(minCh, w, h, radius);
}

function estimateAirlight(rgbNorm: Float32Array, darkCh: Float32Array): [number, number, number] {
  const n = darkCh.length;
  const numTop = Math.max(10, Math.floor(n * 0.001));
  // Threshold via sampling/sorting a lightweight copy or histogram approximation
  const hist = new Uint32Array(1024);
  for (let i = 0; i < n; i++) {
    hist[clamp(Math.floor(darkCh[i] * 1023), 0, 1023)]++;
  }
  let acc = 0;
  let thresh = 0;
  for (let bin = 1023; bin >= 0; bin--) {
    acc += hist[bin];
    if (acc >= numTop) {
      thresh = bin / 1023.0;
      break;
    }
  }
  let bestLum = -1;
  let ar = 0.4, ag = 0.4, ab = 0.4;
  for (let i = 0; i < n; i++) {
    if (darkCh[i] >= thresh) {
      const s = i * 3;
      const lum = 0.299 * rgbNorm[s] + 0.587 * rgbNorm[s + 1] + 0.114 * rgbNorm[s + 2];
      if (lum > bestLum) {
        bestLum = lum;
        ar = rgbNorm[s];
        ag = rgbNorm[s + 1];
        ab = rgbNorm[s + 2];
      }
    }
  }
  return [Math.max(ar, 0.4), Math.max(ag, 0.4), Math.max(ab, 0.4)];
}

export function atmosphericDehaze(
  img: RGBBuffer,
  strength = 0.65,
  transmissionFloor = 0.1,
  patchRadius = 7,
  proxyMaxDim = 640
): RGBBuffer {
  if (strength <= 0.01) return cloneRGB(img);
  const { w, h, data } = img;
  const n = w * h;

  const imgNorm = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) imgNorm[i] = data[i] / 255.0;

  let airlight: [number, number, number];
  let coarseT: Float32Array;
  const omega = 0.95 * clamp(strength, 0.1, 1.0);

  if (proxyMaxDim > 0 && Math.max(w, h) > proxyMaxDim) {
    const scale = proxyMaxDim / Math.max(w, h);
    const pw = Math.max(1, Math.round(w * scale));
    const ph = Math.max(1, Math.round(h * scale));
    const proxy = resizeRGB(img, pw, ph);
    const pn = pw * ph;
    const pNorm = new Float32Array(pn * 3);
    for (let i = 0; i < pn * 3; i++) pNorm[i] = proxy.data[i] / 255.0;
    const pRadius = Math.max(2, Math.round(patchRadius * scale));
    const darkCh = computeDarkChannel(pNorm, pw, ph, pRadius);
    airlight = estimateAirlight(pNorm, darkCh);
    const normByA = new Float32Array(pn * 3);
    for (let i = 0; i < pn; i++) {
      const s = i * 3;
      normByA[s] = pNorm[s] / (airlight[0] + 1e-6);
      normByA[s + 1] = pNorm[s + 1] / (airlight[1] + 1e-6);
      normByA[s + 2] = pNorm[s + 2] / (airlight[2] + 1e-6);
    }
    const darkNorm = computeDarkChannel(normByA, pw, ph, pRadius);
    const coarseSmall = new Float32Array(pn);
    for (let i = 0; i < pn; i++) coarseSmall[i] = clamp(1.0 - omega * darkNorm[i], 0, 1);
    coarseT = resizeGrayLinear({ w: pw, h: ph, data: coarseSmall }, w, h).data;
  } else {
    const darkCh = computeDarkChannel(imgNorm, w, h, patchRadius);
    airlight = estimateAirlight(imgNorm, darkCh);
    const normByA = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const s = i * 3;
      normByA[s] = imgNorm[s] / (airlight[0] + 1e-6);
      normByA[s + 1] = imgNorm[s + 1] / (airlight[1] + 1e-6);
      normByA[s + 2] = imgNorm[s + 2] / (airlight[2] + 1e-6);
    }
    const darkNorm = computeDarkChannel(normByA, w, h, patchRadius);
    coarseT = new Float32Array(n);
    for (let i = 0; i < n; i++) coarseT[i] = clamp(1.0 - omega * darkNorm[i], 0, 1);
  }

  const gray = rgbToGray(img);
  const guide = new Float32Array(n);
  for (let i = 0; i < n; i++) guide[i] = gray.data[i] / 255.0;
  const refinedT = fastGuidedFilterGray(guide, coarseT, w, h, 12, 1e-3, 2, false);

  const out = new Float32Array(n * 3);
  const sClamped = clamp(strength, 0, 1);
  for (let i = 0; i < n; i++) {
    const t = Math.max(refinedT[i], transmissionFloor);
    const d = i * 3;
    for (let c = 0; c < 3; c++) {
      const a = airlight[c];
      const rad = clamp(Math.round(((imgNorm[d + c] - a) / t + a) * 255.0), 0, 255);
      out[d + c] = clamp(rad * sClamped + data[d + c] * (1.0 - sClamped), 0, 255);
    }
  }
  return { w, h, data: out };
}

/**
 * Color Attenuation Prior (CAP) Dehazing (Zhu, Mai & Shao, IEEE TIP 2015).
 * Estimates scene depth linearly from brightness and saturation:
 *   d(x) = θ0 + θ1 * V(x) + θ2 * S(x)
 * Faster than Dark Channel Prior erosion and less prone to sky/foreground halos.
 */
export function capDehaze(
  img: RGBBuffer,
  strength = 0.65,
  transmissionFloor = 0.1,
  proxyMaxDim = 640
): RGBBuffer {
  if (strength <= 0.01) return cloneRGB(img);
  const { w, h, data } = img;
  const n = w * h;
  const imgNorm = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) imgNorm[i] = data[i] / 255.0;

  // Paper-calibrated CAP linear regression coefficients
  const THETA_0 = 0.121779;
  const THETA_1 = 0.959710;
  const THETA_2 = -0.780245;

  const computeDepth = (buf: Float32Array, pxCount: number): Float32Array => {
    const d = new Float32Array(pxCount);
    for (let i = 0; i < pxCount; i++) {
      const s = i * 3;
      const r = buf[s];
      const g = buf[s + 1];
      const b = buf[s + 2];
      const v = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      const sat = v > 1e-5 ? (v - mn) / v : 0;
      d[i] = clamp(THETA_0 + THETA_1 * v + THETA_2 * sat, 0.0, 1.5);
    }
    return d;
  };

  let airlight: [number, number, number];
  let coarseT: Float32Array;
  const beta = 0.9 * clamp(strength, 0.1, 1.0);

  if (proxyMaxDim > 0 && Math.max(w, h) > proxyMaxDim) {
    const scale = proxyMaxDim / Math.max(w, h);
    const pw = Math.max(1, Math.round(w * scale));
    const ph = Math.max(1, Math.round(h * scale));
    const proxy = resizeRGB(img, pw, ph);
    const pn = pw * ph;
    const pNorm = new Float32Array(pn * 3);
    for (let i = 0; i < pn * 3; i++) pNorm[i] = proxy.data[i] / 255.0;
    const pDepth = computeDepth(pNorm, pn);
    airlight = estimateAirlight(pNorm, pDepth);
    const coarseSmall = new Float32Array(pn);
    for (let i = 0; i < pn; i++) coarseSmall[i] = clamp(Math.exp(-beta * pDepth[i]), 0.05, 1.0);
    coarseT = resizeGrayLinear({ w: pw, h: ph, data: coarseSmall }, w, h).data;
  } else {
    const depth = computeDepth(imgNorm, n);
    airlight = estimateAirlight(imgNorm, depth);
    coarseT = new Float32Array(n);
    for (let i = 0; i < n; i++) coarseT[i] = clamp(Math.exp(-beta * depth[i]), 0.05, 1.0);
  }

  const gray = rgbToGray(img);
  const guide = new Float32Array(n);
  for (let i = 0; i < n; i++) guide[i] = gray.data[i] / 255.0;
  const refinedT = fastGuidedFilterGray(guide, coarseT, w, h, 14, 1.5e-3, 2, false);

  const out = new Float32Array(n * 3);
  const sClamped = clamp(strength, 0, 1);
  for (let i = 0; i < n; i++) {
    const t = Math.max(refinedT[i], transmissionFloor);
    const d = i * 3;
    for (let c = 0; c < 3; c++) {
      const a = airlight[c];
      const rad = clamp(Math.round(((imgNorm[d + c] - a) / t + a) * 255.0), 0, 255);
      out[d + c] = clamp(rad * sClamped + data[d + c] * (1.0 - sClamped), 0, 255);
    }
  }
  return { w, h, data: out };
}
