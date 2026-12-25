import { SemanticBreakdown } from '../types/purescale';
import { fastGuidedFilterPairGray } from './filters';
import {
  clamp,
  gaussianBlurGray,
  resizeGrayLinear,
  resizeRGB,
  RGBBuffer,
  rgbToYCrCb,
  sobelGray,
} from './utils';

export interface SemanticMasks {
  w: number;
  h: number;
  sky: Float32Array;
  foliage: Float32Array;
  skin: Float32Array;
  shadow: Float32Array;
  structure: Float32Array;
  breakdown: SemanticBreakdown;
}

function computeSmallSemanticMasks(rgb: RGBBuffer) {
  const { w, h } = rgb;
  const pscale = Math.min(1.0, 640.0 / Math.max(w, h));
  const pw = Math.max(1, Math.round(w * pscale));
  const ph = Math.max(1, Math.round(h * pscale));
  const small = resizeRGB(rgb, pw, ph);
  const pn = pw * ph;

  const { y, cr, cb } = rgbToYCrCb(small);
  const yLum = new Float32Array(pn);
  for (let i = 0; i < pn; i++) yLum[i] = y[i] / 255.0;

  const { gx, gy } = sobelGray(yLum, pw, ph);
  const gradMag = new Float32Array(pn);
  const rawSky = new Float32Array(pn);

  for (let row = 0; row < ph; row++) {
    const vPrior = Math.pow(ph > 1 ? 1.0 - row / (ph - 1) : 1.0, 0.65);
    const rowOff = row * pw;
    for (let col = 0; col < pw; col++) {
      const i = rowOff + col;
      const gm = Math.sqrt(gx[i] * gx[i] + gy[i] * gy[i]);
      gradMag[i] = gm;
      const smooth = Math.exp(-gm * 8.0);
      const s = i * 3;
      const r = small.data[s] / 255.0;
      const g = small.data[s + 1] / 255.0;
      const b = small.data[s + 2] / 255.0;
      const blueDom = clamp((b - Math.max(r, g * 0.95)) * 3.5, 0, 1);
      const brightPrior = clamp((yLum[i] - 0.35) * 3.0, 0, 1);
      rawSky[i] = blueDom * smooth * vPrior * brightPrior;
    }
  }

  const skyBlur = gaussianBlurGray(rawSky, pw, ph, 11, 3.0);
  const skySmall = new Float32Array(pn);
  for (let i = 0; i < pn; i++) skySmall[i] = clamp(skyBlur[i] * 1.5, 0, 1);

  const rawFoliage = new Float32Array(pn);
  for (let i = 0; i < pn; i++) {
    const s = i * 3;
    const r = small.data[s] / 255.0;
    const g = small.data[s + 1] / 255.0;
    const b = small.data[s + 2] / 255.0;
    const greenDom = clamp((g - Math.max(r * 0.9, b)) * 4.0, 0, 1);
    const tex = clamp(gradMag[i] * 4.0, 0, 1);
    rawFoliage[i] = greenDom * (0.4 + 0.6 * tex) * (1.0 - skySmall[i]);
  }
  const folBlur = gaussianBlurGray(rawFoliage, pw, ph, 9, 2.5);
  const folSmall = new Float32Array(pn);
  for (let i = 0; i < pn; i++) folSmall[i] = clamp(folBlur[i] * 1.4, 0, 1);

  const rawSkin = new Float32Array(pn);
  for (let i = 0; i < pn; i++) {
    const crDist = Math.abs(cr[i] - 152.0) / 32.0;
    const cbDist = Math.abs(cb[i] - 105.0) / 30.0;
    const chroma = Math.exp(-(crDist * crDist + cbDist * cbDist));
    const lum = clamp((yLum[i] - 0.06) * 5.0, 0, 1) * clamp((0.98 - yLum[i]) * 5.0, 0, 1);
    rawSkin[i] = chroma * lum * (1.0 - skySmall[i]) * (1.0 - folSmall[i]);
  }
  const skinBlur = gaussianBlurGray(rawSkin, pw, ph, 7, 2.0);
  const skinSmall = new Float32Array(pn);
  const shadowSmall = new Float32Array(pn);
  const structSmall = new Float32Array(pn);
  for (let i = 0; i < pn; i++) {
    skinSmall[i] = clamp(skinBlur[i] * 1.3, 0, 1);
    shadowSmall[i] = clamp((0.18 - yLum[i]) * 6.0, 0, 1);
    structSmall[i] = clamp(gradMag[i] * 3.5, 0, 1) * (1.0 - skySmall[i]);
  }

  return { pw, ph, skySmall, folSmall, skinSmall, shadowSmall, structSmall };
}

function summarizeMasks(
  len: number,
  sky: Float32Array,
  foliage: Float32Array,
  skin: Float32Array,
  shadow: Float32Array,
  structure: Float32Array
): SemanticBreakdown {
  let cSky = 0, cFol = 0, cSkin = 0, cShad = 0, cStruct = 0;
  for (let i = 0; i < len; i++) {
    if (sky[i] > 0.3) cSky++;
    if (foliage[i] > 0.3) cFol++;
    if (skin[i] > 0.3) cSkin++;
    if (shadow[i] > 0.3) cShad++;
    if (structure[i] > 0.3) cStruct++;
  }
  const denom = Math.max(1, len);
  return {
    sky: Math.round((cSky / denom) * 1000) / 1000,
    foliage: Math.round((cFol / denom) * 1000) / 1000,
    skin: Math.round((cSkin / denom) * 1000) / 1000,
    shadow: Math.round((cShad / denom) * 1000) / 1000,
    structure: Math.round((cStruct / denom) * 1000) / 1000,
  };
}

export function extractSemanticBreakdown(rgb: RGBBuffer): SemanticBreakdown {
  const { pw, ph, skySmall, folSmall, skinSmall, shadowSmall, structSmall } = computeSmallSemanticMasks(rgb);
  return summarizeMasks(pw * ph, skySmall, folSmall, skinSmall, shadowSmall, structSmall);
}

export function extractSemanticMasks(rgb: RGBBuffer): SemanticMasks {
  const { w, h } = rgb;
  const totalPixels = w * h;
  const { pw, ph, skySmall, folSmall, skinSmall, shadowSmall, structSmall } = computeSmallSemanticMasks(rgb);

  const sky = resizeGrayLinear({ w: pw, h: ph, data: skySmall }, w, h).data;
  const foliage = resizeGrayLinear({ w: pw, h: ph, data: folSmall }, w, h).data;
  const skin = resizeGrayLinear({ w: pw, h: ph, data: skinSmall }, w, h).data;
  const shadow = resizeGrayLinear({ w: pw, h: ph, data: shadowSmall }, w, h).data;
  const structure = resizeGrayLinear({ w: pw, h: ph, data: structSmall }, w, h).data;

  const breakdown = summarizeMasks(totalPixels, sky, foliage, skin, shadow, structure);

  return { w, h, sky, foliage, skin, shadow, structure, breakdown };
}

export function computeSpatialGuidanceMaps(
  masks: SemanticMasks,
  guideNorm?: Float32Array
): [Float32Array, Float32Array] {
  const n = masks.w * masks.h;
  const detailMap = new Float32Array(n);
  const denoiseMap = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    detailMap[i] = clamp(
      1.0 - 0.85 * masks.sky[i] - 0.6 * masks.shadow[i] - 0.4 * masks.skin[i] + 0.25 * masks.foliage[i] + 0.3 * masks.structure[i],
      0.15,
      1.45
    );
    denoiseMap[i] = clamp(
      1.0 + 0.6 * masks.sky[i] + 0.7 * masks.shadow[i] + 0.35 * masks.skin[i] - 0.3 * masks.foliage[i] - 0.25 * masks.structure[i],
      0.4,
      1.85
    );
  }
  if (guideNorm) {
    return fastGuidedFilterPairGray(guideNorm, detailMap, denoiseMap, masks.w, masks.h, 6, 1e-3, 2, true);
  }
  return [detailMap, denoiseMap];
}
