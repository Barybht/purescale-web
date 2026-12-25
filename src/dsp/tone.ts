import { fastGuidedFilterGray } from './filters';
import { clamp, cloneRGB, resizeGrayArea, resizeGrayLinear, RGBBuffer, rgbToRec709 } from './utils';

export function localToneMapping(
  img: RGBBuffer,
  strength = 0.5,
  highlightRecovery = 0.5,
  shadowBoost = 0.5,
  proxyMaxDim = 480
): RGBBuffer {
  if (strength <= 0.001 && highlightRecovery <= 0.001 && shadowBoost <= 0.001) {
    return cloneRGB(img);
  }
  const { w, h, data } = img;
  const n = w * h;
  const luma = rgbToRec709(img, 1.0 / 255.0).data;

  let base: Float32Array;
  if (proxyMaxDim > 0 && Math.max(w, h) > proxyMaxDim) {
    const scale = proxyMaxDim / Math.max(w, h);
    const pw = Math.max(1, Math.round(w * scale));
    const ph = Math.max(1, Math.round(h * scale));
    const proxyLuma = resizeGrayArea({ w, h, data: luma }, pw, ph).data;
    const proxyR = Math.max(4, Math.round(16 * scale));
    const baseProxy = fastGuidedFilterGray(proxyLuma, proxyLuma, pw, ph, proxyR, 1e-3, 2, false);
    base = resizeGrayLinear({ w: pw, h: ph, data: baseProxy }, w, h).data;
  } else {
    base = fastGuidedFilterGray(luma, luma, w, h, 16, 1e-3, 2, false);
  }

  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const lv = luma[i];
    const b = clamp(base[i], 1e-4, 1.0);
    const detail = clamp((lv + 1e-4) / (b + 1e-4), 1e-2, 8.0);

    const sDiff = Math.max(0, 0.4 - b);
    const shadowLift = shadowBoost * 0.35 * sDiff * Math.sqrt(sDiff);
    const hDiff = Math.max(0, b - 0.6);
    const highComp = highlightRecovery * 0.3 * hDiff * Math.sqrt(hDiff);

    const baseCurved = clamp(b + shadowLift - highComp, 1e-4, 1.0);
    const baseFinal = (1.0 - strength) * b + strength * baseCurved;
    const newLuma = clamp(baseFinal * (1.0 + (detail - 1.0) * (1.0 + 0.15 * strength)), 0, 1);
    const ratio = clamp(newLuma / (lv + 1e-4), 0.25, 2.5);

    const d = i * 3;
    const r = data[d];
    const g = data[d + 1];
    const bl = data[d + 2];
    if (highlightRecovery > 0.01) {
      const maxCh = Math.max(r, g, bl);
      if (maxCh > 225) {
        const clipMask = clamp((maxCh - 225.0) / 30.0, 0, 1);
        const desat = highlightRecovery * 0.7 * clipMask;
        const effRatio = ratio * (1.0 - desat);
        const effOffset = newLuma * (255.0 * desat);
        out[d] = clamp(Math.round(r * effRatio + effOffset), 0, 255);
        out[d + 1] = clamp(Math.round(g * effRatio + effOffset), 0, 255);
        out[d + 2] = clamp(Math.round(bl * effRatio + effOffset), 0, 255);
        continue;
      }
    }
    out[d] = clamp(Math.round(r * ratio), 0, 255);
    out[d + 1] = clamp(Math.round(g * ratio), 0, 255);
    out[d + 2] = clamp(Math.round(bl * ratio), 0, 255);
  }
  return { w, h, data: out };
}

function srgbToLinear(v: number): number {
  return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

function linearToSrgb(v: number): number {
  const c = clamp(v, 0, 1);
  return c <= 0.0031308 ? c * 12.92 : 1.055 * Math.pow(c, 1.0 / 2.4) - 0.055;
}

/** Blender AgX 6th-order polynomial contrast approximation (Troy Sobotka / Benjamin Wrensch). */
function agxDefaultContrastApprox(x: number): number {
  const x2 = x * x;
  const x4 = x2 * x2;
  return (
    +15.5 * x4 * x2
    - 40.14 * x4 * x
    + 31.96 * x4
    - 6.868 * x2 * x
    + 0.4298 * x2
    + 0.1191 * x
    - 0.00232
  );
}

// Column-major AgX inset & outset matrices (Rec.709 / sRGB primaries)
const AGX_INSET = [
  0.842479062253094, 0.0784335999999992, 0.0792237451477643,
  0.0423282422610123, 0.878468636469772, 0.0791661274605434,
  0.0423756549057051, 0.0784336, 0.879142973793104,
];

const AGX_OUTSET = [
  1.19687900512017, -0.0980208811401368, -0.0990297440797205,
  -0.0528968517574562, 1.15190312990417, -0.0989611768448433,
  -0.0529716355144438, -0.0980434501171241, 1.15107367264116,
];

/**
 * AgX display/tone transform.
 * Rotates primaries inward before applying the log2 toe/shoulder curve so
 * high-intensity highlights roll off and desaturate toward white instead of
 * skewing hues or hard-clipping.
 */
export function agxToneTransform(
  img: RGBBuffer,
  strength = 1.0,
  lookPunch = 1.0
): RGBBuffer {
  if (strength <= 0.005) return cloneRGB(img);
  const { w, h, data } = img;
  const n = w * h;
  const out = new Float32Array(n * 3);
  const mix = clamp(strength, 0, 1);
  const power = clamp(lookPunch, 0.5, 1.8);
  const satGain = 1.0 + (power - 1.0) * 0.35;

  const MIN_EV = -12.47393;
  const MAX_EV = 4.026069;
  const INV_EV_RANGE = 1.0 / (MAX_EV - MIN_EV);
  // Subtle linear exposure lift so standard sRGB midtones sit centered in the AgX curve
  const exposureScale = 1.38;

  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const lr = srgbToLinear(clamp(data[s] / 255.0, 0, 1)) * exposureScale;
    const lg = srgbToLinear(clamp(data[s + 1] / 255.0, 0, 1)) * exposureScale;
    const lb = srgbToLinear(clamp(data[s + 2] / 255.0, 0, 1)) * exposureScale;

    // AgX Inset
    let r = AGX_INSET[0] * lr + AGX_INSET[1] * lg + AGX_INSET[2] * lb;
    let g = AGX_INSET[3] * lr + AGX_INSET[4] * lg + AGX_INSET[5] * lb;
    let b = AGX_INSET[6] * lr + AGX_INSET[7] * lg + AGX_INSET[8] * lb;

    // Log2 encoding
    r = clamp((Math.log2(Math.max(r, 1e-10)) - MIN_EV) * INV_EV_RANGE, 0, 1);
    g = clamp((Math.log2(Math.max(g, 1e-10)) - MIN_EV) * INV_EV_RANGE, 0, 1);
    b = clamp((Math.log2(Math.max(b, 1e-10)) - MIN_EV) * INV_EV_RANGE, 0, 1);

    // Base sigmoid
    r = clamp(agxDefaultContrastApprox(r), 0, 1);
    g = clamp(agxDefaultContrastApprox(g), 0, 1);
    b = clamp(agxDefaultContrastApprox(b), 0, 1);

    // Optional AgX Punchy look (power + saturation compensation)
    if (Math.abs(power - 1.0) > 1e-3) {
      r = Math.pow(r, power);
      g = Math.pow(g, power);
      b = Math.pow(b, power);
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      r = clamp(lum + satGain * (r - lum), 0, 1);
      g = clamp(lum + satGain * (g - lum), 0, 1);
      b = clamp(lum + satGain * (b - lum), 0, 1);
    }

    // Undo AgX sigmoid display gamma (2.2) into linear before outset
    r = Math.pow(r, 2.2);
    g = Math.pow(g, 2.2);
    b = Math.pow(b, 2.2);

    // AgX Outset back to Rec.709 / sRGB linear
    const or = AGX_OUTSET[0] * r + AGX_OUTSET[1] * g + AGX_OUTSET[2] * b;
    const og = AGX_OUTSET[3] * r + AGX_OUTSET[4] * g + AGX_OUTSET[5] * b;
    const ob = AGX_OUTSET[6] * r + AGX_OUTSET[7] * g + AGX_OUTSET[8] * b;

    const sr = linearToSrgb(or) * 255.0;
    const sg = linearToSrgb(og) * 255.0;
    const sb = linearToSrgb(ob) * 255.0;

    out[s] = clamp(mix * sr + (1.0 - mix) * data[s], 0, 255);
    out[s + 1] = clamp(mix * sg + (1.0 - mix) * data[s + 1], 0, 255);
    out[s + 2] = clamp(mix * sb + (1.0 - mix) * data[s + 2], 0, 255);
  }
  return { w, h, data: out };
}
