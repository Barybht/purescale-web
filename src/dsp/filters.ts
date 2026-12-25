import {
  boxFilterGray,
  clamp,
  cloneRGB,
  reflect101,
  resizeGrayArea,
  resizeGrayLinear,
  RGBBuffer,
  rgbToGray,
} from './utils';

/**
 * Builds a reflect101-padded 2D Summed Area Table (integral image) with margin `pad`
 * so any directional half-window query within [-pad, +pad] completes in O(1).
 */
function buildPaddedSAT(
  src: Float32Array,
  w: number,
  h: number,
  pad: number,
  stride = 1,
  offset = 0,
  reuseSat?: Float64Array,
  reuseMapX?: Int32Array
): { sat: Float64Array; satStride: number } {
  const pw = w + pad * 2;
  const ph = h + pad * 2;
  const satStride = pw + 1;
  const needed = satStride * (ph + 1);
  const sat = reuseSat && reuseSat.length >= needed ? reuseSat : new Float64Array(needed);

  let mapX: Int32Array;
  if (reuseMapX && reuseMapX.length >= pw) {
    mapX = reuseMapX;
  } else {
    mapX = new Int32Array(pw);
    for (let px = 0; px < pw; px++) {
      mapX[px] = reflect101(px - pad, w);
    }
  }

  for (let py = 0; py < ph; py++) {
    const sy = reflect101(py - pad, h) * w;
    const satPrevRow = py * satStride;
    const satCurRow = (py + 1) * satStride;
    let rowSum = 0;
    for (let px = 0; px < pw; px++) {
      rowSum += src[(sy + mapX[px]) * stride + offset];
      sat[satCurRow + px + 1] = sat[satPrevRow + px + 1] + rowSum;
    }
  }
  return { sat, satStride };
}

/**
 * Evaluates a corner-anchored box mean over shifted bounds [r1..r2, c1..c2]
 * in O(1) per pixel using a prebuilt reflect101-padded Summed Area Table.
 */
function querySATBoxMean(
  sat: Float64Array,
  satStride: number,
  w: number,
  h: number,
  pad: number,
  r1: number,
  r2: number,
  c1: number,
  c2: number,
  out: Float32Array
): void {
  const kh = r2 - r1 + 1;
  const kw = c2 - c1 + 1;
  const inv = 1 / (kw * kh);
  const yBase = pad + r1;
  const yEndOff = pad + r2 + 1;
  const xBase = pad + c1;
  const xEndOff = pad + c2 + 1;

  for (let y = 0; y < h; y++) {
    const row0 = (y + yBase) * satStride;
    const row1 = (y + yEndOff) * satStride;
    const dstRow = y * w;
    for (let x = 0; x < w; x++) {
      const x0 = x + xBase;
      const x1 = x + xEndOff;
      out[dstRow + x] = (sat[row1 + x1] - sat[row0 + x1] - sat[row1 + x0] + sat[row0 + x0]) * inv;
    }
  }
}

/**
 * Side Window Filter (SWF) for edge- and corner-preserving denoising.
 * Evaluates 8 directional half-windows (NW, NE, SW, SE, U, D, L, R) sharing
 * the center pixel and selects the window with minimum score per pixel.
 * Runs at native 1:1 pixel resolution (tiled with exact receptive-field overlap
 * for large images so crisp edges and micro-detail are never blurred).
 */
function sideWindowFilterTile(
  srcData: Float32Array,
  w: number,
  h: number,
  r: number,
  iterations: number,
  sigmaEff: number
): Float32Array {
  const n = w * h;
  let cur = new Float32Array(srcData);
  const origGray = new Float32Array(n);
  const gray = new Float32Array(n);
  const graySq = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const g = 0.2126 * cur[s] + 0.7152 * cur[s + 1] + 0.0722 * cur[s + 2];
    origGray[i] = g;
    gray[i] = g;
    graySq[i] = g * g;
  }

  const windows: [number, number, number, number][] = [
    [-r, 0, -r, 0], // NW
    [-r, 0, 0, r],  // NE
    [0, r, -r, 0],  // SW
    [0, r, 0, r],   // SE
    [-r, 0, -r, r], // U
    [0, r, -r, r],  // D
    [-r, r, -r, 0], // L
    [-r, r, 0, r],  // R
  ];

  const gMean = new Float32Array(n);
  const gSqMean = new Float32Array(n);
  const mR = new Float32Array(n);
  const mG = new Float32Array(n);
  const mB = new Float32Array(n);
  const bestScore = new Float32Array(n);
  let nextBuf = new Float32Array(cur.length);

  const pw = w + r * 2;
  const ph = h + r * 2;
  const satStride = pw + 1;
  const satLen = satStride * (ph + 1);
  const mapX = new Int32Array(pw);
  for (let px = 0; px < pw; px++) mapX[px] = reflect101(px - r, w);
  const satGBuf = new Float64Array(satLen);
  const satGSqBuf = new Float64Array(satLen);
  const satRBuf = new Float64Array(satLen);
  const satGchBuf = new Float64Array(satLen);
  const satBBuf = new Float64Array(satLen);

  for (let it = 0; it < iterations; it++) {
    bestScore.fill(1e9);
    nextBuf.set(cur);

    const satG = buildPaddedSAT(gray, w, h, r, 1, 0, satGBuf, mapX);
    const satGSq = buildPaddedSAT(graySq, w, h, r, 1, 0, satGSqBuf, mapX);
    const satR = buildPaddedSAT(cur, w, h, r, 3, 0, satRBuf, mapX);
    const satGch = buildPaddedSAT(cur, w, h, r, 3, 1, satGchBuf, mapX);
    const satB = buildPaddedSAT(cur, w, h, r, 3, 2, satBBuf, mapX);

    for (const [r1, r2, c1, c2] of windows) {
      querySATBoxMean(satG.sat, satG.satStride, w, h, r, r1, r2, c1, c2, gMean);
      querySATBoxMean(satGSq.sat, satGSq.satStride, w, h, r, r1, r2, c1, c2, gSqMean);
      querySATBoxMean(satR.sat, satR.satStride, w, h, r, r1, r2, c1, c2, mR);
      querySATBoxMean(satGch.sat, satGch.satStride, w, h, r, r1, r2, c1, c2, mG);
      querySATBoxMean(satB.sat, satB.satStride, w, h, r, r1, r2, c1, c2, mB);

      for (let i = 0; i < n; i++) {
        const gVar = Math.max(0, gSqMean[i] - gMean[i] * gMean[i]);
        // Linear-scale std penalty keeps edge-window selection consistent across contrast ranges
        const score = Math.abs(gMean[i] - gray[i]) + 0.14 * Math.sqrt(gVar);
        if (score < bestScore[i]) {
          bestScore[i] = score;
          const d = i * 3;
          nextBuf[d] = mR[i];
          nextBuf[d + 1] = mG[i];
          nextBuf[d + 2] = mB[i];
        }
      }
    }

    const prev = cur;
    cur = nextBuf;
    nextBuf = prev;
    if (it + 1 < iterations) {
      for (let i = 0; i < n; i++) {
        const s = i * 3;
        const g = 0.2126 * cur[s] + 0.7152 * cur[s + 1] + 0.0722 * cur[s + 2];
        gray[i] = g;
        graySq[i] = g * g;
      }
    }
  }

  // Softly protect genuine 1px strokes/peaks where even the best half-window differs sharply from source
  const detailGate = Math.max(9.0, sigmaEff * 2.5);
  for (let i = 0; i < n; i++) {
    const d = i * 3;
    const gOut = 0.2126 * cur[d] + 0.7152 * cur[d + 1] + 0.0722 * cur[d + 2];
    const diff = Math.abs(gOut - origGray[i]);
    if (diff > detailGate) {
      const keep = clamp(detailGate / (diff + 1e-4), 0.2, 1.0);
      cur[d] = keep * cur[d] + (1 - keep) * srcData[d];
      cur[d + 1] = keep * cur[d + 1] + (1 - keep) * srcData[d + 1];
      cur[d + 2] = keep * cur[d + 2] + (1 - keep) * srcData[d + 2];
    }
  }
  return cur;
}

export function sideWindowFilter(
  img: RGBBuffer,
  radius = 2,
  iterations = 1,
  noiseSigma: number | null = null,
  _proxyMaxDim = 0
): RGBBuffer {
  if (radius <= 0 || iterations <= 0) return cloneRGB(img);
  if (noiseSigma !== null && noiseSigma < 1.8 && radius <= 2 && iterations <= 1) {
    return cloneRGB(img);
  }

  // Near-uniform fast path using direct strided sampling (avoids allocating a full-res grayscale copy)
  const strideY = Math.max(1, Math.ceil(img.h / 160));
  const strideX = Math.max(1, Math.ceil(img.w / 160));
  let sum = 0;
  let sumSq = 0;
  let count = 0;
  const imgData = img.data;
  for (let y = 0; y < img.h; y += strideY) {
    const row = y * img.w;
    for (let x = 0; x < img.w; x += strideX) {
      const s = (row + x) * 3;
      const g = 0.299 * imgData[s] + 0.587 * imgData[s + 1] + 0.114 * imgData[s + 2];
      sum += g;
      sumSq += g * g;
      count++;
    }
  }
  const mean = sum / Math.max(1, count);
  const variance = Math.max(0, sumSq / Math.max(1, count) - mean * mean);
  if (Math.sqrt(variance) < 0.75) {
    return cloneRGB(img);
  }

  const { w, h, data } = img;
  const r = Math.min(3, Math.max(1, radius));
  const sigmaEff = noiseSigma !== null && noiseSigma > 0 ? noiseSigma : 3.2 + r * 1.6;
  const tileSize = 768;

  if (w <= 896 && h <= 896) {
    const res = sideWindowFilterTile(data, w, h, r, iterations, sigmaEff);
    for (let i = 0; i < res.length; i++) res[i] = clamp(res[i], 0, 255);
    return { w, h, data: res };
  }

  // Exact 1:1 overlapping tile processing to bound SAT memory without downscaling
  const margin = r * iterations + 2;
  const out = new Float32Array(w * h * 3);
  for (let y0 = 0; y0 < h; y0 += tileSize) {
    const y1 = Math.min(h, y0 + tileSize);
    const py0 = Math.max(0, y0 - margin);
    const py1 = Math.min(h, y1 + margin);
    const th = py1 - py0;

    for (let x0 = 0; x0 < w; x0 += tileSize) {
      const x1 = Math.min(w, x0 + tileSize);
      const px0 = Math.max(0, x0 - margin);
      const px1 = Math.min(w, x1 + margin);
      const tw = px1 - px0;

      const tileIn = new Float32Array(tw * th * 3);
      for (let ty = 0; ty < th; ty++) {
        const srcRow = ((py0 + ty) * w + px0) * 3;
        tileIn.set(data.subarray(srcRow, srcRow + tw * 3), ty * tw * 3);
      }

      const tileOut = sideWindowFilterTile(tileIn, tw, th, r, iterations, sigmaEff);
      const innerW = x1 - x0;
      const offX = x0 - px0;
      for (let y = y0; y < y1; y++) {
        const srcStart = ((y - py0) * tw + offX) * 3;
        const dstStart = (y * w + x0) * 3;
        for (let k = 0; k < innerW * 3; k++) {
          out[dstStart + k] = clamp(tileOut[srcStart + k], 0, 255);
        }
      }
    }
  }
  return { w, h, data: out };
}

/**
 * Subsampled Fast Guided Filter (He et al., ECCV 2010 / TPAMI 2013)
 * Single-channel guide, single-channel float32 src.
 */
export function fastGuidedFilterGray(
  guide: Float32Array,
  src: Float32Array,
  w: number,
  h: number,
  radius = 8,
  eps = 1e-3,
  subsample = 4,
  isGain = false
): Float32Array {
  if (radius <= 0 || w === 0 || h === 0) return new Float32Array(src);
  const s = Math.max(1, subsample);
  const sw = Math.max(1, Math.floor(w / s));
  const sh = Math.max(1, Math.floor(h / s));

  const gSub = s > 1 ? resizeGrayArea({ w, h, data: guide }, sw, sh).data : guide;
  const pSub = s > 1 ? resizeGrayArea({ w, h, data: src }, sw, sh).data : src;

  const rSub = Math.max(1, Math.floor(radius / s));
  const sn = sw * sh;
  const gp = new Float32Array(sn);
  const gg = new Float32Array(sn);
  for (let i = 0; i < sn; i++) {
    gp[i] = gSub[i] * pSub[i];
    gg[i] = gSub[i] * gSub[i];
  }

  const meanG = boxFilterGray(gSub, sw, sh, rSub);
  const meanP = boxFilterGray(pSub, sw, sh, rSub);
  const corrGP = boxFilterGray(gp, sw, sh, rSub);
  const corrGG = boxFilterGray(gg, sw, sh, rSub);

  const a = new Float32Array(sn);
  const b = new Float32Array(sn);
  for (let i = 0; i < sn; i++) {
    const varG = corrGG[i] - meanG[i] * meanG[i];
    const ai = (corrGP[i] - meanG[i] * meanP[i]) / (varG + eps);
    a[i] = ai;
    b[i] = meanP[i] - ai * meanG[i];
  }

  const meanA = boxFilterGray(a, sw, sh, rSub);
  const meanB = boxFilterGray(b, sw, sh, rSub);

  const meanAUp = s > 1 ? resizeGrayLinear({ w: sw, h: sh, data: meanA }, w, h).data : meanA;
  const meanBUp = s > 1 ? resizeGrayLinear({ w: sw, h: sh, data: meanB }, w, h).data : meanB;

  let ceiling = 1.0;
  if (isGain) {
    let mx = 1.0;
    for (let i = 0; i < src.length; i++) if (src[i] > mx) mx = src[i];
    ceiling = mx;
  }

  const out = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) {
    out[i] = clamp(meanAUp[i] * guide[i] + meanBUp[i], 0, ceiling);
  }
  return out;
}

/** Shared-guide Fast Guided Filter for two single-channel gain/weight maps */
export function fastGuidedFilterPairGray(
  guide: Float32Array,
  srcA: Float32Array,
  srcB: Float32Array,
  w: number,
  h: number,
  radius = 8,
  eps = 1e-3,
  subsample = 4,
  isGain = false
): [Float32Array, Float32Array] {
  if (radius <= 0 || w === 0 || h === 0) return [new Float32Array(srcA), new Float32Array(srcB)];
  const s = Math.max(1, subsample);
  const sw = Math.max(1, Math.floor(w / s));
  const sh = Math.max(1, Math.floor(h / s));

  const gSub = s > 1 ? resizeGrayArea({ w, h, data: guide }, sw, sh).data : guide;
  const rSub = Math.max(1, Math.floor(radius / s));
  const sn = sw * sh;
  const gg = new Float32Array(sn);
  for (let i = 0; i < sn; i++) gg[i] = gSub[i] * gSub[i];
  const meanG = boxFilterGray(gSub, sw, sh, rSub);
  const corrGG = boxFilterGray(gg, sw, sh, rSub);
  const varG = new Float32Array(sn);
  for (let i = 0; i < sn; i++) varG[i] = corrGG[i] - meanG[i] * meanG[i];

  const filterOne = (src: Float32Array): Float32Array => {
    const pSub = s > 1 ? resizeGrayArea({ w, h, data: src }, sw, sh).data : src;
    const gp = new Float32Array(sn);
    for (let i = 0; i < sn; i++) gp[i] = gSub[i] * pSub[i];
    const meanP = boxFilterGray(pSub, sw, sh, rSub);
    const corrGP = boxFilterGray(gp, sw, sh, rSub);
    const a = new Float32Array(sn);
    const b = new Float32Array(sn);
    for (let i = 0; i < sn; i++) {
      const ai = (corrGP[i] - meanG[i] * meanP[i]) / (varG[i] + eps);
      a[i] = ai;
      b[i] = meanP[i] - ai * meanG[i];
    }
    const meanA = boxFilterGray(a, sw, sh, rSub);
    const meanB = boxFilterGray(b, sw, sh, rSub);
    const meanAUp = s > 1 ? resizeGrayLinear({ w: sw, h: sh, data: meanA }, w, h).data : meanA;
    const meanBUp = s > 1 ? resizeGrayLinear({ w: sw, h: sh, data: meanB }, w, h).data : meanB;
    let ceiling = 1.0;
    if (isGain) {
      for (let i = 0; i < src.length; i++) if (src[i] > ceiling) ceiling = src[i];
    }
    const out = new Float32Array(w * h);
    for (let i = 0; i < w * h; i++) {
      out[i] = clamp(meanAUp[i] * guide[i] + meanBUp[i], 0, ceiling);
    }
    return out;
  };

  return [filterOne(srcA), filterOne(srcB)];
}

/** Fast Guided Filter with grayscale guide [0..1] on RGBBuffer [0..255] */
export function fastGuidedFilterRGB(
  guide: Float32Array,
  src: RGBBuffer,
  radius = 8,
  eps = 0.04,
  subsample = 4
): RGBBuffer {
  const { w, h, data } = src;
  const n = w * h;
  const chR = new Float32Array(n);
  const chG = new Float32Array(n);
  const chB = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    chR[i] = data[s] / 255.0;
    chG[i] = data[s + 1] / 255.0;
    chB[i] = data[s + 2] / 255.0;
  }
  const fR = fastGuidedFilterGray(guide, chR, w, h, radius, eps, subsample, false);
  const fG = fastGuidedFilterGray(guide, chG, w, h, radius, eps, subsample, false);
  const fB = fastGuidedFilterGray(guide, chB, w, h, radius, eps, subsample, false);
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const d = i * 3;
    out[d] = clamp(Math.round(fR[i] * 255.0), 0, 255);
    out[d + 1] = clamp(Math.round(fG[i] * 255.0), 0, 255);
    out[d + 2] = clamp(Math.round(fB[i] * 255.0), 0, 255);
  }
  return { w, h, data: out };
}

/**
 * Side-Window Guided Filter (SWGF) with Edge Tangent Flow regularization.
 * Evaluates local linear regression (a * g + b) across all 8 directional half-windows
 * sharing the center pixel, choosing the window minimizing residual + variance penalty
 * for crisp, halo-free gradient and edge preservation at 1:1 native pixel resolution.
 */
function sideWindowGuidedFilterTile(
  srcData: Float32Array,
  w: number,
  h: number,
  r: number,
  iterations: number,
  eps: number
): Float32Array {
  const n = w * h;
  const windows: [number, number, number, number][] = [
    [-r, 0, -r, 0], // NW
    [-r, 0, 0, r],  // NE
    [0, r, -r, 0],  // SW
    [0, r, 0, r],   // SE
    [-r, 0, -r, r], // U
    [0, r, -r, r],  // D
    [-r, r, -r, 0], // L
    [-r, r, 0, r],  // R
  ];

  // Work in normalized [0..1] RGB for numerically stable local linear fit
  let cur = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) cur[i] = srcData[i] / 255.0;

  const guide = new Float32Array(n);
  const gg = new Float32Array(n);
  const gpR = new Float32Array(n);
  const gpG = new Float32Array(n);
  const gpB = new Float32Array(n);
  const meanG = new Float32Array(n);
  const meanGG = new Float32Array(n);
  const meanR = new Float32Array(n);
  const meanGch = new Float32Array(n);
  const meanB = new Float32Array(n);
  const corrR = new Float32Array(n);
  const corrG = new Float32Array(n);
  const corrB = new Float32Array(n);

  const bestScore = new Float32Array(n);
  let nextBuf = new Float32Array(cur.length);

  const pw = w + r * 2;
  const ph = h + r * 2;
  const satStride = pw + 1;
  const satLen = satStride * (ph + 1);
  const mapX = new Int32Array(pw);
  for (let px = 0; px < pw; px++) mapX[px] = reflect101(px - r, w);
  const satGBuf = new Float64Array(satLen);
  const satGGBuf = new Float64Array(satLen);
  const satRBuf = new Float64Array(satLen);
  const satGchBuf = new Float64Array(satLen);
  const satBBuf = new Float64Array(satLen);
  const satGpRBuf = new Float64Array(satLen);
  const satGpGBuf = new Float64Array(satLen);
  const satGpBBuf = new Float64Array(satLen);

  for (let it = 0; it < iterations; it++) {
    for (let i = 0; i < n; i++) {
      const s = i * 3;
      const g = 0.2126 * cur[s] + 0.7152 * cur[s + 1] + 0.0722 * cur[s + 2];
      guide[i] = g;
      gg[i] = g * g;
      gpR[i] = g * cur[s];
      gpG[i] = g * cur[s + 1];
      gpB[i] = g * cur[s + 2];
    }

    bestScore.fill(1e9);
    nextBuf.set(cur);

    const satG = buildPaddedSAT(guide, w, h, r, 1, 0, satGBuf, mapX);
    const satGG = buildPaddedSAT(gg, w, h, r, 1, 0, satGGBuf, mapX);
    const satR = buildPaddedSAT(cur, w, h, r, 3, 0, satRBuf, mapX);
    const satGch = buildPaddedSAT(cur, w, h, r, 3, 1, satGchBuf, mapX);
    const satB = buildPaddedSAT(cur, w, h, r, 3, 2, satBBuf, mapX);
    const satGpR = buildPaddedSAT(gpR, w, h, r, 1, 0, satGpRBuf, mapX);
    const satGpG = buildPaddedSAT(gpG, w, h, r, 1, 0, satGpGBuf, mapX);
    const satGpB = buildPaddedSAT(gpB, w, h, r, 1, 0, satGpBBuf, mapX);

    for (const [r1, r2, c1, c2] of windows) {
      querySATBoxMean(satG.sat, satG.satStride, w, h, r, r1, r2, c1, c2, meanG);
      querySATBoxMean(satGG.sat, satGG.satStride, w, h, r, r1, r2, c1, c2, meanGG);
      querySATBoxMean(satR.sat, satR.satStride, w, h, r, r1, r2, c1, c2, meanR);
      querySATBoxMean(satGch.sat, satGch.satStride, w, h, r, r1, r2, c1, c2, meanGch);
      querySATBoxMean(satB.sat, satB.satStride, w, h, r, r1, r2, c1, c2, meanB);
      querySATBoxMean(satGpR.sat, satGpR.satStride, w, h, r, r1, r2, c1, c2, corrR);
      querySATBoxMean(satGpG.sat, satGpG.satStride, w, h, r, r1, r2, c1, c2, corrG);
      querySATBoxMean(satGpB.sat, satGpB.satStride, w, h, r, r1, r2, c1, c2, corrB);

      for (let i = 0; i < n; i++) {
        const g0 = guide[i];
        const mG = meanG[i];
        const varG = Math.max(0, meanGG[i] - mG * mG);
        const invDen = 1.0 / (varG + eps);

        const aR = clamp((corrR[i] - mG * meanR[i]) * invDen, -0.4, 1.45);
        const bR = meanR[i] - aR * mG;
        const estR = clamp(aR * g0 + bR, 0, 1);

        const aG = clamp((corrG[i] - mG * meanGch[i]) * invDen, -0.4, 1.45);
        const bG = meanGch[i] - aG * mG;
        const estG = clamp(aG * g0 + bG, 0, 1);

        const aB = clamp((corrB[i] - mG * meanB[i]) * invDen, -0.4, 1.45);
        const bB = meanB[i] - aB * mG;
        const estB = clamp(aB * g0 + bB, 0, 1);

        const s = i * 3;
        const err = Math.abs(estR - cur[s]) + Math.abs(estG - cur[s + 1]) + Math.abs(estB - cur[s + 2]);
        const score = err + 0.16 * Math.sqrt(varG);
        if (score < bestScore[i]) {
          bestScore[i] = score;
          nextBuf[s] = estR;
          nextBuf[s + 1] = estG;
          nextBuf[s + 2] = estB;
        }
      }
    }

    const prev = cur;
    cur = nextBuf;
    nextBuf = prev;
  }

  for (let i = 0; i < cur.length; i++) {
    cur[i] = clamp(cur[i] * 255.0, 0, 255);
  }
  return cur;
}

export function sideWindowGuidedFilter(
  img: RGBBuffer,
  radius = 2,
  iterations = 1,
  noiseSigma: number | null = null,
  _proxyMaxDim = 0
): RGBBuffer {
  if (radius <= 0 || iterations <= 0) return cloneRGB(img);
  if (noiseSigma !== null && noiseSigma < 1.5 && radius <= 2 && iterations <= 1) {
    return cloneRGB(img);
  }

  const { w, h, data } = img;
  const r = Math.min(3, Math.max(1, radius));
  const sigmaEff = noiseSigma !== null && noiseSigma > 0 ? noiseSigma : 3.0 + r * 1.8;
  // Adaptive regularization in normalized [0..1] scale: responsive to fine texture, smooth in flat patches
  const eps = Math.pow(clamp(sigmaEff / 255.0, 0.005, 0.11), 2) * 1.25;
  const tileSize = 640;

  if (w <= 768 && h <= 768) {
    return { w, h, data: sideWindowGuidedFilterTile(data, w, h, r, iterations, eps) };
  }

  // Exact 1:1 overlapping tile processing to bound SAT memory without downscaling blur
  const margin = r * iterations + 2;
  const out = new Float32Array(w * h * 3);
  for (let y0 = 0; y0 < h; y0 += tileSize) {
    const y1 = Math.min(h, y0 + tileSize);
    const py0 = Math.max(0, y0 - margin);
    const py1 = Math.min(h, y1 + margin);
    const th = py1 - py0;

    for (let x0 = 0; x0 < w; x0 += tileSize) {
      const x1 = Math.min(w, x0 + tileSize);
      const px0 = Math.max(0, x0 - margin);
      const px1 = Math.min(w, x1 + margin);
      const tw = px1 - px0;

      const tileIn = new Float32Array(tw * th * 3);
      for (let ty = 0; ty < th; ty++) {
        const srcRow = ((py0 + ty) * w + px0) * 3;
        tileIn.set(data.subarray(srcRow, srcRow + tw * 3), ty * tw * 3);
      }

      const tileOut = sideWindowGuidedFilterTile(tileIn, tw, th, r, iterations, eps);
      const innerW = x1 - x0;
      const offX = x0 - px0;
      for (let y = y0; y < y1; y++) {
        const srcStart = ((y - py0) * tw + offX) * 3;
        const dstStart = (y * w + x0) * 3;
        out.set(tileOut.subarray(srcStart, srcStart + innerW * 3), dstStart);
      }
    }
  }
  return { w, h, data: out };
}

/** Single-level 2D Haar DWT forward transform on a single channel (even dimensions required). */
function haar2DForward(
  src: Float32Array,
  w: number,
  h: number
): { ll: Float32Array; lh: Float32Array; hl: Float32Array; hh: Float32Array; hw: number; hhDim: number } {
  const hw = w >> 1;
  const hhDim = h >> 1;
  const m = hw * hhDim;
  const ll = new Float32Array(m);
  const lh = new Float32Array(m);
  const hl = new Float32Array(m);
  const hh = new Float32Array(m);
  for (let y = 0; y < hhDim; y++) {
    const r0 = y * 2 * w;
    const r1 = (y * 2 + 1) * w;
    const dstRow = y * hw;
    for (let x = 0; x < hw; x++) {
      const c = x * 2;
      const a = src[r0 + c];
      const b = src[r0 + c + 1];
      const cc = src[r1 + c];
      const d = src[r1 + c + 1];
      const idx = dstRow + x;
      ll[idx] = 0.5 * (a + b + cc + d);
      lh[idx] = 0.5 * (a + b - cc - d);
      hl[idx] = 0.5 * (a - b + cc - d);
      hh[idx] = 0.5 * (a - b - cc + d);
    }
  }
  return { ll, lh, hl, hh, hw, hhDim };
}

function haar2DInverse(
  ll: Float32Array,
  lh: Float32Array,
  hl: Float32Array,
  hh: Float32Array,
  hw: number,
  hhDim: number
): Float32Array {
  const w = hw * 2;
  const h = hhDim * 2;
  const out = new Float32Array(w * h);
  for (let y = 0; y < hhDim; y++) {
    const r0 = y * 2 * w;
    const r1 = (y * 2 + 1) * w;
    const srcRow = y * hw;
    for (let x = 0; x < hw; x++) {
      const idx = srcRow + x;
      const vll = ll[idx];
      const vlh = lh[idx];
      const vhl = hl[idx];
      const vhh = hh[idx];
      const c = x * 2;
      out[r0 + c] = 0.5 * (vll + vlh + vhl + vhh);
      out[r0 + c + 1] = 0.5 * (vll + vlh - vhl - vhh);
      out[r1 + c] = 0.5 * (vll - vlh + vhl - vhh);
      out[r1 + c + 1] = 0.5 * (vll - vlh - vhl + vhh);
    }
  }
  return out;
}

function bayesShrinkSubband(band: Float32Array, sigmaSq: number, gain: number): void {
  const n = band.length;
  if (n === 0 || sigmaSq <= 1e-6) return;
  let energy = 0;
  for (let i = 0; i < n; i++) energy += band[i] * band[i];
  const varY = energy / n;
  const varX = varY - sigmaSq;
  const sigma = Math.sqrt(sigmaSq);
  // GGD BayesShrink optimal threshold capped to preserve subtle micro-texture
  const rawThresh =
    varX > 1e-4 ? (sigmaSq / Math.sqrt(varX)) * gain : sigma * Math.min(2.4, 1.55 * gain);
  const thresh = Math.min(rawThresh, sigma * 2.8 * Math.min(gain, 1.55));
  for (let i = 0; i < n; i++) {
    const v = band[i];
    const av = Math.abs(v);
    if (av <= thresh) {
      band[i] = 0;
    } else {
      band[i] = v > 0 ? av - thresh : -(av - thresh);
    }
  }
}

function estimateChannelSigmaMAD(hh: Float32Array): number {
  const n = hh.length;
  if (n === 0) return 0;
  // Subsample large bands to bound median cost
  const stride = Math.max(1, Math.floor(n / 16384));
  const sampleLen = Math.ceil(n / stride);
  const absArr = new Float32Array(sampleLen);
  let k = 0;
  for (let i = 0; i < n; i += stride) absArr[k++] = Math.abs(hh[i]);
  absArr.subarray(0, k).sort();
  const med = absArr[k >> 1];
  return med / 0.6745;
}

function denoiseChannelBayesShrink(
  src: Float32Array,
  w: number,
  h: number,
  l1Gain: number,
  l2Gain: number,
  sigmaOverride: number | null
): Float32Array {
  // Pad to multiple of 4 using reflect-101 so 2-level Haar DWT is exact
  const pw = Math.ceil(w / 4) * 4;
  const ph = Math.ceil(h / 4) * 4;
  let padded: Float32Array;
  if (pw === w && ph === h) {
    padded = src;
  } else {
    padded = new Float32Array(pw * ph);
    for (let y = 0; y < ph; y++) {
      const sy = reflect101(y, h) * w;
      const dy = y * pw;
      for (let x = 0; x < pw; x++) {
        padded[dy + x] = src[sy + reflect101(x, w)];
      }
    }
  }

  const l1 = haar2DForward(padded, pw, ph);
  const estSigma = sigmaOverride !== null && sigmaOverride > 0 ? sigmaOverride : estimateChannelSigmaMAD(l1.hh);
  const sigmaSq = estSigma * estSigma;

  // Coarser L2 uses lighter gain/scale so mid-scale texture stays crisp instead of waxy
  const l2 = haar2DForward(l1.ll, l1.hw, l1.hhDim);
  bayesShrinkSubband(l2.lh, sigmaSq * 0.45, l2Gain);
  bayesShrinkSubband(l2.hl, sigmaSq * 0.45, l2Gain);
  bayesShrinkSubband(l2.hh, sigmaSq * 0.6, l2Gain);
  const recLL = haar2DInverse(l2.ll, l2.lh, l2.hl, l2.hh, l2.hw, l2.hhDim);

  bayesShrinkSubband(l1.lh, sigmaSq, l1Gain);
  bayesShrinkSubband(l1.hl, sigmaSq, l1Gain);
  bayesShrinkSubband(l1.hh, sigmaSq * 1.1, l1Gain);
  const rec = haar2DInverse(recLL, l1.lh, l1.hl, l1.hh, l1.hw, l1.hhDim);

  if (pw === w && ph === h) return rec;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    out.set(rec.subarray(y * pw, y * pw + w), y * w);
  }
  return out;
}

/**
 * BayesShrink 2-level Haar Wavelet Denoising (Chang, Yu & Vetterli, TIP 2000).
 * Runs in decorrelated YCrCb space with cycle spinning to suppress chroma
 * noise more strongly than luminance detail.
 */
export function bayesShrinkWaveletDenoise(
  img: RGBBuffer,
  intensity = 40,
  noiseSigma: number | null = null,
  chromaSigma: number | null = null
): RGBBuffer {
  if (intensity <= 0) return cloneRGB(img);
  const { w, h, data } = img;
  const n = w * h;
  const lumaGain = clamp(intensity / 45.0, 0.22, 1.65);
  const lumaL2Gain = Math.min(lumaGain, 1.25);
  const chromaGain = clamp(intensity / 36.0, 0.3, 2.2);
  const chromaL2Gain = Math.min(chromaGain, 1.65);

  const chY = new Float32Array(n);
  const chCr = new Float32Array(n);
  const chCb = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const r = data[s];
    const g = data[s + 1];
    const b = data[s + 2];
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    chY[i] = y;
    chCr[i] = (r - y) * 0.713 + 128.0;
    chCb[i] = (b - y) * 0.564 + 128.0;
  }

  // Average 2 translation shifts ((0,0) and (1,1)) to suppress Haar block edges while staying fast
  const runShifted = (
    ch: Float32Array,
    sigma: number | null,
    l1G: number,
    l2G: number
  ): Float32Array => {
    const base = denoiseChannelBayesShrink(ch, w, h, l1G, l2G, sigma);
    const shifted = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      const sy = reflect101(y - 1, h) * w;
      const dy = y * w;
      for (let x = 0; x < w; x++) {
        shifted[dy + x] = ch[sy + reflect101(x - 1, w)];
      }
    }
    const denShifted = denoiseChannelBayesShrink(shifted, w, h, l1G, l2G, sigma);
    const out = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      const sy = reflect101(y + 1, h) * w;
      const dy = y * w;
      for (let x = 0; x < w; x++) {
        out[dy + x] = 0.5 * (base[dy + x] + denShifted[sy + reflect101(x + 1, w)]);
      }
    }
    return out;
  };

  const lumaSig = noiseSigma !== null && noiseSigma > 0 ? noiseSigma : null;
  const chromaSig = chromaSigma !== null && chromaSigma > 0 ? chromaSigma : null;

  const dY = runShifted(chY, lumaSig, lumaGain, lumaL2Gain);
  const dCr = runShifted(chCr, chromaSig, chromaGain, chromaL2Gain);
  const dCb = runShifted(chCb, chromaSig, chromaGain, chromaL2Gain);

  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const y = dY[i];
    const r = y + (dCr[i] - 128.0) / 0.713;
    const b = y + (dCb[i] - 128.0) / 0.564;
    const g = (y - 0.299 * r - 0.114 * b) / 0.587;
    const d = i * 3;
    out[d] = clamp(r, 0, 255);
    out[d + 1] = clamp(g, 0, 255);
    out[d + 2] = clamp(b, 0, 255);
  }
  return { w, h, data: out };
}
