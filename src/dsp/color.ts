import { clamp, cloneRGB, RGBBuffer } from './utils';

const LUT_SRGB2LIN = new Float32Array(256);
for (let i = 0; i < 256; i++) {
  const v = i / 255.0;
  LUT_SRGB2LIN[i] = v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4);
}

const LUT_SIZE = 4096;
const LUT_LIN2SRGB = new Float32Array(LUT_SIZE);
for (let i = 0; i < LUT_SIZE; i++) {
  const v = i / (LUT_SIZE - 1);
  LUT_LIN2SRGB[i] = v <= 0.0031308 ? v * 12.92 : 1.055 * Math.pow(v, 1.0 / 2.4) - 0.055;
}

// Inverse of M1 and M2 (Bjorn Ottosson Oklab)
const M1 = [
  0.4122214708, 0.5363325363, 0.0514459929,
  0.2119034982, 0.6806995451, 0.1073969566,
  0.0883024619, 0.2817188376, 0.6299787005,
];
const M2 = [
  0.2104542553, 0.7936177850, -0.0040720468,
  1.9779984951, -2.4285922050, 0.4505937099,
  0.0259040371, 0.7827717662, -0.8086757660,
];

function invert3x3(m: number[]): number[] {
  const [a, b, c, d, e, f, g, h, i] = m;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const C = d * h - e * g;
  const D = -(b * i - c * h);
  const E = a * i - c * g;
  const F = -(a * h - b * g);
  const G = b * f - c * e;
  const H = -(a * f - c * d);
  const I = a * e - b * d;
  const det = a * A + b * B + c * C;
  const inv = 1.0 / det;
  return [A * inv, D * inv, G * inv, B * inv, E * inv, H * inv, C * inv, F * inv, I * inv];
}

const M1_INV = invert3x3(M1);
const M2_INV = invert3x3(M2);

// Full CIECAM16 CAT16 chromatic adaptation matrix
const M_CAT = [
  0.401288, 0.650173, -0.051461,
  -0.250268, 1.204414, 0.045854,
  -0.002079, 0.048952, 0.953127,
];
const M_CAT_INV = invert3x3(M_CAT);

function matMul3x3(a: number[], b: number[]): number[] {
  const out = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      out[r * 3 + c] =
        a[r * 3] * b[c] +
        a[r * 3 + 1] * b[3 + c] +
        a[r * 3 + 2] * b[6 + c];
    }
  }
  return out;
}

export function oklabVibrance(img: RGBBuffer, boost = 1.1): RGBBuffer {
  if (Math.abs(boost - 1.0) < 1e-3) return cloneRGB(img);
  const { w, h, data } = img;
  const n = w * h;
  const out = new Float32Array(n * 3);

  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const rByte = clamp(Math.round(data[s]), 0, 255);
    const gByte = clamp(Math.round(data[s + 1]), 0, 255);
    const bByte = clamp(Math.round(data[s + 2]), 0, 255);
    if (rByte === gByte && gByte === bByte) {
      out[s] = data[s];
      out[s + 1] = data[s + 1];
      out[s + 2] = data[s + 2];
      continue;
    }

    const lr = LUT_SRGB2LIN[rByte];
    const lg = LUT_SRGB2LIN[gByte];
    const lb = LUT_SRGB2LIN[bByte];

    const l = Math.cbrt(Math.max(0, M1[0] * lr + M1[1] * lg + M1[2] * lb));
    const m = Math.cbrt(Math.max(0, M1[3] * lr + M1[4] * lg + M1[5] * lb));
    const sc = Math.cbrt(Math.max(0, M1[6] * lr + M1[7] * lg + M1[8] * lb));

    const L = M2[0] * l + M2[1] * m + M2[2] * sc;
    const a = M2[3] * l + M2[4] * m + M2[5] * sc;
    const b = M2[6] * l + M2[7] * m + M2[8] * sc;

    const shadowMask = clamp((L - 0.03) / 0.12, 0, 1);
    const effectiveBoost = 1.0 + (boost - 1.0) * shadowMask;
    const chroma = Math.sqrt(a * a + b * b);
    const gain = 1.0 + (effectiveBoost - 1.0) / (1.0 + 2.0 * chroma);

    const as = a * gain;
    const bs = b * gain;

    const lc = M2_INV[0] * L + M2_INV[1] * as + M2_INV[2] * bs;
    const mc = M2_INV[3] * L + M2_INV[4] * as + M2_INV[5] * bs;
    const scc = M2_INV[6] * L + M2_INV[7] * as + M2_INV[8] * bs;

    const l3 = lc * lc * lc;
    const m3 = mc * mc * mc;
    const s3 = scc * scc * scc;

    const rLin = clamp(M1_INV[0] * l3 + M1_INV[1] * m3 + M1_INV[2] * s3, 0, 1);
    const gLin = clamp(M1_INV[3] * l3 + M1_INV[4] * m3 + M1_INV[5] * s3, 0, 1);
    const bLin = clamp(M1_INV[6] * l3 + M1_INV[7] * m3 + M1_INV[8] * s3, 0, 1);

    out[s] = LUT_LIN2SRGB[Math.round(rLin * (LUT_SIZE - 1))] * 255.0;
    out[s + 1] = LUT_LIN2SRGB[Math.round(gLin * (LUT_SIZE - 1))] * 255.0;
    out[s + 2] = LUT_LIN2SRGB[Math.round(bLin * (LUT_SIZE - 1))] * 255.0;
  }
  return { w, h, data: out };
}

export function bradfordCat16WhiteBalance(
  img: RGBBuffer,
  temperatureOffset = 0,
  tintOffset = 0
): RGBBuffer {
  if (temperatureOffset === 0 && tintOffset === 0) return cloneRGB(img);
  const deltaK = temperatureOffset / 100.0;
  const deltaTint = tintOffset / 100.0;
  const diag = [
    1.0 + 0.18 * deltaK + 0.1 * deltaTint, 0, 0,
    0, 1.0 + 0.04 * deltaK - 0.2 * deltaTint, 0,
    0, 0, 1.0 - 0.22 * deltaK + 0.1 * deltaTint,
  ];
  const t = matMul3x3(matMul3x3(M_CAT_INV, diag), M_CAT);
  const { w, h, data } = img;
  const n = w * h;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const r = data[s];
    const g = data[s + 1];
    const b = data[s + 2];
    out[s] = clamp(t[0] * r + t[1] * g + t[2] * b, 0, 255);
    out[s + 1] = clamp(t[3] * r + t[4] * g + t[5] * b, 0, 255);
    out[s + 2] = clamp(t[6] * r + t[7] * g + t[8] * b, 0, 255);
  }
  return { w, h, data: out };
}

// ---------- Okhsl (Björn Ottosson) gamut-safe vibrance ----------

function okToe(x: number): number {
  const k1 = 0.206;
  const k2 = 0.03;
  const k3 = (1 + k1) / (1 + k2);
  return 0.5 * (k3 * x - k1 + Math.sqrt((k3 * x - k1) * (k3 * x - k1) + 4 * k2 * k3 * x));
}

function okToeInv(x: number): number {
  const k1 = 0.206;
  const k2 = 0.03;
  const k3 = (1 + k1) / (1 + k2);
  return (x * x + k1 * x) / (k3 * (x + k2));
}

function oklabToLinRgb(L: number, a: number, b: number): [number, number, number] {
  const lc = M2_INV[0] * L + M2_INV[1] * a + M2_INV[2] * b;
  const mc = M2_INV[3] * L + M2_INV[4] * a + M2_INV[5] * b;
  const sc = M2_INV[6] * L + M2_INV[7] * a + M2_INV[8] * b;
  const l3 = lc * lc * lc;
  const m3 = mc * mc * mc;
  const s3 = sc * sc * sc;
  return [
    M1_INV[0] * l3 + M1_INV[1] * m3 + M1_INV[2] * s3,
    M1_INV[3] * l3 + M1_INV[4] * m3 + M1_INV[5] * s3,
    M1_INV[6] * l3 + M1_INV[7] * m3 + M1_INV[8] * s3,
  ];
}

function findMaxSaturation(a: number, b: number): number {
  // Fast binary search for sRGB gamut boundary at hue (a, b)
  let k0: number, k1: number, k2: number, k3: number, k4: number, wl: number, wm: number, ws: number;
  if (-1.88170328 * a - 0.80936493 * b > 1) {
    k0 = 1.19086277; k1 = 1.76576728; k2 = 0.59662641; k3 = 0.75515197; k4 = 0.56771245;
    wl = 4.0767416621; wm = -3.3077115913; ws = 0.2309699292;
  } else if (1.81444104 * a - 1.19445276 * b > 1) {
    k0 = 0.73956515; k1 = -0.45954404; k2 = 0.08285427; k3 = 0.1254107; k4 = 0.14503204;
    wl = -1.2684380046; wm = 2.6097574011; ws = -0.3413193965;
  } else {
    k0 = 1.35733652; k1 = -0.00915799; k2 = -1.1513021; k3 = -0.50559606; k4 = 0.00692167;
    wl = -0.0041960863; wm = -0.7034186147; ws = 1.707614701;
  }
  let S = k0 + k1 * a + k2 * b + k3 * a * a + k4 * a * b;
  const kL = 0.3963377774 * a + 0.2158037573 * b;
  const kM = -0.1055613458 * a - 0.0638541728 * b;
  const kS = -0.0894841775 * a - 1.291485548 * b;
  const l = 1 + S * kL;
  const m = 1 + S * kM;
  const s = 1 + S * kS;
  const f = wl * l * l * l + wm * m * m * m + ws * s * s * s;
  const f1 = 3 * (wl * kL * l * l + wm * kM * m * m + ws * kS * s * s);
  if (Math.abs(f1) > 1e-6) S -= f / f1;
  return Math.max(0.0, S);
}

function getStMax(a: number, b: number): [number, number] {
  const S = findMaxSaturation(a, b);
  const [lr, lg, lb] = oklabToLinRgb(1, S * a, S * b);
  const Lcusp = Math.cbrt(1.0 / Math.max(1e-6, lr, lg, lb));
  const Ccusp = Lcusp * S;
  return [Ccusp / Math.max(1e-6, Lcusp), Ccusp / Math.max(1e-6, 1 - Lcusp)];
}

/**
 * Okhsl gamut-safe perceptual vibrance.
 * Normalizes chroma against the sRGB gamut cusp for each pixel's hue and
 * lightness so muted colors gain saturation without clipping or hue shift.
 */
export function okhslVibrance(img: RGBBuffer, boost = 1.1): RGBBuffer {
  if (Math.abs(boost - 1.0) < 1e-3) return cloneRGB(img);
  const { w, h, data } = img;
  const n = w * h;
  const out = new Float32Array(n * 3);

  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const rByte = clamp(Math.round(data[s]), 0, 255);
    const gByte = clamp(Math.round(data[s + 1]), 0, 255);
    const bByte = clamp(Math.round(data[s + 2]), 0, 255);
    if (rByte === gByte && gByte === bByte) {
      out[s] = data[s];
      out[s + 1] = data[s + 1];
      out[s + 2] = data[s + 2];
      continue;
    }

    const lr = LUT_SRGB2LIN[rByte];
    const lg = LUT_SRGB2LIN[gByte];
    const lb = LUT_SRGB2LIN[bByte];

    const l = Math.cbrt(Math.max(0, M1[0] * lr + M1[1] * lg + M1[2] * lb));
    const m = Math.cbrt(Math.max(0, M1[3] * lr + M1[4] * lg + M1[5] * lb));
    const sc = Math.cbrt(Math.max(0, M1[6] * lr + M1[7] * lg + M1[8] * lb));

    const L = M2[0] * l + M2[1] * m + M2[2] * sc;
    const a = M2[3] * l + M2[4] * m + M2[5] * sc;
    const b = M2[6] * l + M2[7] * m + M2[8] * sc;

    const C = Math.sqrt(a * a + b * b);
    if (C < 1e-5 || L <= 0.001 || L >= 0.999) {
      out[s] = data[s];
      out[s + 1] = data[s + 1];
      out[s + 2] = data[s + 2];
      continue;
    }

    const aHat = a / C;
    const bHat = b / C;
    const [stMax0, stMax1] = getStMax(aHat, bHat);
    const cMaxAtL = Math.max(1e-5, Math.min(L * stMax0, (1 - L) * stMax1));
    const sat = clamp(C / cMaxAtL, 0, 1);

    // Smooth toe-protected vibrance curve inside normalized Okhsl [0..1]
    const lToe = okToe(L);
    const shadowMask = clamp((lToe - 0.04) / 0.14, 0, 1);
    const delta = (boost - 1.0) * shadowMask;
    const satNew = clamp(sat + delta * sat * (1.0 - sat) * 1.45, 0, 1);

    const newL = okToeInv(lToe);
    const cNew = satNew * cMaxAtL;
    const [rLin, gLin, bLin] = oklabToLinRgb(newL, aHat * cNew, bHat * cNew);

    out[s] = LUT_LIN2SRGB[Math.round(clamp(rLin, 0, 1) * (LUT_SIZE - 1))] * 255.0;
    out[s + 1] = LUT_LIN2SRGB[Math.round(clamp(gLin, 0, 1) * (LUT_SIZE - 1))] * 255.0;
    out[s + 2] = LUT_LIN2SRGB[Math.round(clamp(bLin, 0, 1) * (LUT_SIZE - 1))] * 255.0;
  }
  return { w, h, data: out };
}

// ---------- JzAzBz (Safdar et al. 2017) HDR perceptual vibrance ----------

const JZ_B = 1.15;
const JZ_G = 0.66;
const JZ_C1 = 3424 / 4096;
const JZ_C2 = 2413 / 4096 * 32;
const JZ_C3 = 2392 / 4096 * 32;
const JZ_N = 2610 / 16384;
const JZ_P = 1.7 * 2523 / 32;
const JZ_D = -0.56;
const JZ_D0 = 1.6295499532821566e-11;

const JZ_RGB2XYZ = [
  0.4124564, 0.3575761, 0.1804375,
  0.2126729, 0.7151522, 0.0721750,
  0.0193339, 0.1191920, 0.9503041,
];
const JZ_XYZ2RGB = invert3x3(JZ_RGB2XYZ);

const JZ_XYZ2LMS = [
  0.41478972, 0.579999, 0.0146480,
  -0.2015100, 1.120649, 0.0531008,
  -0.0166008, 0.264800, 0.6684799,
];
const JZ_LMS2XYZ = invert3x3(JZ_XYZ2LMS);

const JZ_LMS2IZAZBZ = [
  0.5, 0.5, 0,
  3.524000, -4.066708, 0.542708,
  0.199076, 1.096799, -1.295875,
];
const JZ_IZAZBZ2LMS = invert3x3(JZ_LMS2IZAZBZ);

function pqForward(v: number): number {
  const vn = Math.pow(Math.max(0, v) / 10000.0, JZ_N);
  return Math.pow((JZ_C1 + JZ_C2 * vn) / (1.0 + JZ_C3 * vn), JZ_P);
}

function pqInverse(v: number): number {
  const vp = Math.pow(clamp(v, 0, 1), 1.0 / JZ_P);
  const num = Math.max(0, vp - JZ_C1);
  const den = Math.max(1e-12, JZ_C2 - JZ_C3 * vp);
  return 10000.0 * Math.pow(num / den, 1.0 / JZ_N);
}

/**
 * JzAzBz HDR-uniform perceptual vibrance.
 * Encodes sRGB into PQ-adapted JzAzBz (scaled to 203 cd/m^2 SDR reference white)
 * to preserve hue linearity in shadows, blues, and highlights.
 */
export function jzazbzVibrance(img: RGBBuffer, boost = 1.1): RGBBuffer {
  if (Math.abs(boost - 1.0) < 1e-3) return cloneRGB(img);
  const { w, h, data } = img;
  const n = w * h;
  const out = new Float32Array(n * 3);
  const REF_WHITE = 203.0; // ITU-R BT.2408 SDR white

  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const rByte = clamp(Math.round(data[s]), 0, 255);
    const gByte = clamp(Math.round(data[s + 1]), 0, 255);
    const bByte = clamp(Math.round(data[s + 2]), 0, 255);
    if (rByte === gByte && gByte === bByte) {
      out[s] = data[s];
      out[s + 1] = data[s + 1];
      out[s + 2] = data[s + 2];
      continue;
    }

    const lr = LUT_SRGB2LIN[rByte] * REF_WHITE;
    const lg = LUT_SRGB2LIN[gByte] * REF_WHITE;
    const lb = LUT_SRGB2LIN[bByte] * REF_WHITE;

    const X = JZ_RGB2XYZ[0] * lr + JZ_RGB2XYZ[1] * lg + JZ_RGB2XYZ[2] * lb;
    const Y = JZ_RGB2XYZ[3] * lr + JZ_RGB2XYZ[4] * lg + JZ_RGB2XYZ[5] * lb;
    const Z = JZ_RGB2XYZ[6] * lr + JZ_RGB2XYZ[7] * lg + JZ_RGB2XYZ[8] * lb;

    const Xp = JZ_B * X - (JZ_B - 1) * Z;
    const Yp = JZ_G * Y - (JZ_G - 1) * X;

    const L = pqForward(JZ_XYZ2LMS[0] * Xp + JZ_XYZ2LMS[1] * Yp + JZ_XYZ2LMS[2] * Z);
    const M = pqForward(JZ_XYZ2LMS[3] * Xp + JZ_XYZ2LMS[4] * Yp + JZ_XYZ2LMS[5] * Z);
    const S = pqForward(JZ_XYZ2LMS[6] * Xp + JZ_XYZ2LMS[7] * Yp + JZ_XYZ2LMS[8] * Z);

    const Iz = JZ_LMS2IZAZBZ[0] * L + JZ_LMS2IZAZBZ[1] * M;
    const az = JZ_LMS2IZAZBZ[3] * L + JZ_LMS2IZAZBZ[4] * M + JZ_LMS2IZAZBZ[5] * S;
    const bz = JZ_LMS2IZAZBZ[6] * L + JZ_LMS2IZAZBZ[7] * M + JZ_LMS2IZAZBZ[8] * S;

    const Jz = ((1 + JZ_D) * Iz) / (1 + JZ_D * Iz) - JZ_D0;
    const chroma = Math.sqrt(az * az + bz * bz);
    const shadowMask = clamp((Jz - 0.008) / 0.035, 0, 1);
    const effBoost = 1.0 + (boost - 1.0) * shadowMask;
    const gain = 1.0 + (effBoost - 1.0) / (1.0 + 9.0 * chroma);

    const azS = az * gain;
    const bzS = bz * gain;

    const L2 = pqInverse(JZ_IZAZBZ2LMS[0] * Iz + JZ_IZAZBZ2LMS[1] * azS + JZ_IZAZBZ2LMS[2] * bzS);
    const M2 = pqInverse(JZ_IZAZBZ2LMS[3] * Iz + JZ_IZAZBZ2LMS[4] * azS + JZ_IZAZBZ2LMS[5] * bzS);
    const S2 = pqInverse(JZ_IZAZBZ2LMS[6] * Iz + JZ_IZAZBZ2LMS[7] * azS + JZ_IZAZBZ2LMS[8] * bzS);

    const Xp2 = JZ_LMS2XYZ[0] * L2 + JZ_LMS2XYZ[1] * M2 + JZ_LMS2XYZ[2] * S2;
    const Yp2 = JZ_LMS2XYZ[3] * L2 + JZ_LMS2XYZ[4] * M2 + JZ_LMS2XYZ[5] * S2;
    const Z2 = JZ_LMS2XYZ[6] * L2 + JZ_LMS2XYZ[7] * M2 + JZ_LMS2XYZ[8] * S2;

    const X2 = (Xp2 + (JZ_B - 1) * Z2) / JZ_B;
    const Y2 = (Yp2 + (JZ_G - 1) * X2) / JZ_G;

    const rLin = clamp((JZ_XYZ2RGB[0] * X2 + JZ_XYZ2RGB[1] * Y2 + JZ_XYZ2RGB[2] * Z2) / REF_WHITE, 0, 1);
    const gLin = clamp((JZ_XYZ2RGB[3] * X2 + JZ_XYZ2RGB[4] * Y2 + JZ_XYZ2RGB[5] * Z2) / REF_WHITE, 0, 1);
    const bLin = clamp((JZ_XYZ2RGB[6] * X2 + JZ_XYZ2RGB[7] * Y2 + JZ_XYZ2RGB[8] * Z2) / REF_WHITE, 0, 1);

    out[s] = LUT_LIN2SRGB[Math.round(rLin * (LUT_SIZE - 1))] * 255.0;
    out[s + 1] = LUT_LIN2SRGB[Math.round(gLin * (LUT_SIZE - 1))] * 255.0;
    out[s + 2] = LUT_LIN2SRGB[Math.round(bLin * (LUT_SIZE - 1))] * 255.0;
  }
  return { w, h, data: out };
}
