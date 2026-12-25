import {
  clamp,
  cloneRGB,
  gaussianBlurGray,
  GrayBuffer,
  resizeGrayLinear,
  RGBBuffer,
  rgbToYCrCb,
  yCrCbToRGB,
} from './utils';

function pyrDownGray(src: GrayBuffer): GrayBuffer {
  const blurred = gaussianBlurGray(src.data, src.w, src.h, 5, 1.0);
  const nw = Math.max(1, (src.w + 1) >> 1);
  const nh = Math.max(1, (src.h + 1) >> 1);
  const out = new Float32Array(nw * nh);
  for (let y = 0; y < nh; y++) {
    const sy = Math.min(src.h - 1, y * 2) * src.w;
    for (let x = 0; x < nw; x++) {
      out[y * nw + x] = blurred[sy + Math.min(src.w - 1, x * 2)];
    }
  }
  return { w: nw, h: nh, data: out };
}

function pyrUpGray(src: GrayBuffer, targetW: number, targetH: number): GrayBuffer {
  const up = resizeGrayLinear(src, targetW, targetH);
  const smoothed = gaussianBlurGray(up.data, targetW, targetH, 5, 1.0);
  return { w: targetW, h: targetH, data: smoothed };
}

function edgePreservingDetailTransfer(
  band: GrayBuffer,
  gain: number,
  threshold: number,
  mask: GrayBuffer | null
): GrayBuffer {
  if (Math.abs(gain - 1.0) < 1e-4 && !mask) return band;
  const n = band.w * band.h;
  const scaledMask = mask
    ? mask.w === band.w && mask.h === band.h
      ? mask.data
      : resizeGrayLinear(mask, band.w, band.h).data
    : null;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const v = band.data[i];
    const transition = Math.exp(-Math.abs(v) / (threshold + 1e-5));
    let eff = 1.0 + (gain - 1.0) * transition;
    if (scaledMask) {
      eff = 1.0 + (eff - 1.0) * scaledMask[i];
    }
    out[i] = v * eff;
  }
  return { w: band.w, h: band.h, data: out };
}

export function multiscaleLaplacianFilter(
  img: RGBBuffer,
  microTextureGain = 1.25,
  structureBoost = 1.1,
  noiseDamping = 0.0,
  dynamicRangeCompression = 0.0,
  spatialDetailMask: Float32Array | null = null
): RGBBuffer {
  if (
    Math.abs(microTextureGain - 1.0) < 0.02 &&
    Math.abs(structureBoost - 1.0) < 0.02 &&
    noiseDamping < 0.02 &&
    dynamicRangeCompression < 0.02
  ) {
    return cloneRGB(img);
  }

  const { w, h } = img;
  const n = w * h;
  const { y, cr, cb } = rgbToYCrCb(img);
  const yNorm = new Float32Array(n);
  for (let i = 0; i < n; i++) yNorm[i] = y[i] / 255.0;

  // 4-level Gaussian pyramid
  const gauss: GrayBuffer[] = [{ w, h, data: yNorm }];
  for (let k = 0; k < 3; k++) {
    gauss.push(pyrDownGray(gauss[k]));
  }

  // Laplacian bands L0, L1, L2
  const lap: GrayBuffer[] = [];
  for (let k = 0; k < 3; k++) {
    const gk = gauss[k];
    const up = pyrUpGray(gauss[k + 1], gk.w, gk.h);
    const band = new Float32Array(gk.w * gk.h);
    for (let i = 0; i < band.length; i++) band[i] = gk.data[i] - up.data[i];
    lap.push({ w: gk.w, h: gk.h, data: band });
  }
  const baseG3 = { w: gauss[3].w, h: gauss[3].h, data: new Float32Array(gauss[3].data) };

  // L0 soft shrinkage
  if (noiseDamping > 0.01) {
    const thresh = noiseDamping * 0.03;
    const d0 = lap[0].data;
    for (let i = 0; i < d0.length; i++) {
      const av = Math.abs(d0[i]);
      d0[i] = d0[i] >= 0 ? Math.max(0, av - thresh) : -Math.max(0, av - thresh);
    }
  }

  const maskBuf: GrayBuffer | null = spatialDetailMask ? { w, h, data: spatialDetailMask } : null;
  lap[1] = edgePreservingDetailTransfer(lap[1], microTextureGain, 0.07, maskBuf);
  lap[2] = edgePreservingDetailTransfer(lap[2], structureBoost, 0.15, maskBuf);

  if (dynamicRangeCompression > 0.01) {
    const bd = baseG3.data;
    for (let i = 0; i < bd.length; i++) {
      const compressed = Math.pow(clamp(bd[i], 1e-4, 1.0), 0.85);
      bd[i] = (1.0 - dynamicRangeCompression) * bd[i] + dynamicRangeCompression * compressed;
    }
  }

  // Reconstruct
  let cur: GrayBuffer = baseG3;
  for (let k = lap.length - 1; k >= 0; k--) {
    const band = lap[k];
    const up = pyrUpGray(cur, band.w, band.h);
    const sum = new Float32Array(band.w * band.h);
    for (let i = 0; i < sum.length; i++) sum[i] = up.data[i] + band.data[i];
    cur = { w: band.w, h: band.h, data: sum };
  }

  const yOut = new Float32Array(n);
  for (let i = 0; i < n; i++) yOut[i] = clamp(Math.round(cur.data[i] * 255.0), 0, 255);
  return yCrCbToRGB(yOut, cr, cb, w, h);
}

/**
 * Fast Local Laplacian Filter (Aubry et al., ACM TOG 2014).
 * Evaluates an edge-aware remapping curve at N=8 sampled intensity levels,
 * builds a Laplacian pyramid for each remapped image, and linearly interpolates
 * pyramid coefficients per pixel using the original Gaussian pyramid value.
 */
export function fastLocalLaplacianFilter(
  img: RGBBuffer,
  microTextureGain = 1.25,
  structureBoost = 1.1,
  noiseDamping = 0.0,
  dynamicRangeCompression = 0.0,
  spatialDetailMask: Float32Array | null = null
): RGBBuffer {
  if (
    Math.abs(microTextureGain - 1.0) < 0.02 &&
    Math.abs(structureBoost - 1.0) < 0.02 &&
    noiseDamping < 0.02 &&
    dynamicRangeCompression < 0.02
  ) {
    return cloneRGB(img);
  }

  const { w, h } = img;
  const n = w * h;
  const { y, cr, cb } = rgbToYCrCb(img);
  const yNorm = new Float32Array(n);
  for (let i = 0; i < n; i++) yNorm[i] = clamp(y[i] / 255.0, 0, 1);

  const levels = 3; // 3 detail levels (L0, L1, L2) + base G3
  const gaussOrig: GrayBuffer[] = [{ w, h, data: yNorm }];
  for (let k = 0; k < levels; k++) {
    gaussOrig.push(pyrDownGray(gaussOrig[k]));
  }

  // Output Laplacian pyramid coefficients initialized to zero
  const outLap: GrayBuffer[] = [];
  for (let k = 0; k < levels; k++) {
    outLap.push({
      w: gaussOrig[k].w,
      h: gaussOrig[k].h,
      data: new Float32Array(gaussOrig[k].w * gaussOrig[k].h),
    });
  }

  // Map UI gains into LLF remapping curve parameters
  const avgDetail = 0.55 * microTextureGain + 0.45 * structureBoost;
  // alpha < 1 boosts detail, alpha > 1 smooths
  const alpha = clamp(1.0 / Math.max(0.45, Math.pow(avgDetail, 1.35)), 0.35, 2.0);
  const sigmaR = 0.16;
  const beta = 1.0 - clamp(dynamicRangeCompression, 0, 1) * 0.55;
  const numSamples = 8;
  const stepSize = 1.0 / (numSamples - 1);
  const invStep = numSamples - 1;
  const invSigmaR = 1.0 / sigmaR;
  const lutMax = 1024;
  const powLut = new Float32Array(lutMax + 1);
  for (let i = 0; i <= lutMax; i++) {
    powLut[i] = sigmaR * Math.pow(i / lutMax, alpha);
  }
  const noiseThresh = noiseDamping * 0.04;
  const invNoiseThresh = noiseDamping > 0.01 ? 1.0 / noiseThresh : 0;

  const remapped = new Float32Array(n);

  for (let sIdx = 0; sIdx < numSamples; sIdx++) {
    const gRef = sIdx * stepSize;

    // Apply piecewise remapping function r(i, gRef)
    for (let i = 0; i < n; i++) {
      const val = yNorm[i];
      const diff = val - gRef;
      const adiff = Math.abs(diff);
      if (adiff <= sigmaR) {
        // Detail band around reference intensity
        const uIdx = Math.min(lutMax, (adiff * invSigmaR * lutMax + 0.5) | 0);
        const sign = diff >= 0 ? 1.0 : -1.0;
        let detailShift = powLut[uIdx];
        if (noiseDamping > 0.01 && adiff < noiseThresh) {
          detailShift *= adiff * invNoiseThresh;
        }
        remapped[i] = clamp(gRef + sign * detailShift, 0, 1);
      } else {
        // Edge / large-scale contrast band
        const sign = diff >= 0 ? 1.0 : -1.0;
        remapped[i] = clamp(gRef + sign * (sigmaR + beta * (adiff - sigmaR)), 0, 1);
      }
    }

    // Build Laplacian pyramid of the remapped image
    const gPyr: GrayBuffer[] = [{ w, h, data: remapped }];
    for (let k = 0; k < levels; k++) {
      gPyr.push(pyrDownGray(gPyr[k]));
    }

    for (let k = 0; k < levels; k++) {
      const gk = gPyr[k];
      const up = pyrUpGray(gPyr[k + 1], gk.w, gk.h);
      const origLevel = gaussOrig[k].data;
      const dst = outLap[k].data;
      const len = gk.w * gk.h;
      for (let i = 0; i < len; i++) {
        const wSample = 1.0 - Math.abs(origLevel[i] - gRef) * invStep;
        if (wSample > 0) {
          dst[i] += wSample * (gk.data[i] - up.data[i]);
        }
      }
    }
  }

  // Blend per-pixel using optional spatial detail mask
  if (spatialDetailMask) {
    for (let k = 0; k < levels; k++) {
      const gk = gaussOrig[k];
      const upOrig = pyrUpGray(gaussOrig[k + 1], gk.w, gk.h);
      const mData =
        gk.w === w && gk.h === h
          ? spatialDetailMask
          : resizeGrayLinear({ w, h, data: spatialDetailMask }, gk.w, gk.h).data;
      const dst = outLap[k].data;
      const len = gk.w * gk.h;
      for (let i = 0; i < len; i++) {
        const origLap = gk.data[i] - upOrig.data[i];
        const m = clamp(mData[i], 0, 1.5);
        dst[i] = origLap + (dst[i] - origLap) * clamp(m, 0, 1);
      }
    }
  }

  // Apply gentle base dynamic-range compression on G3
  const baseG3: GrayBuffer = {
    w: gaussOrig[levels].w,
    h: gaussOrig[levels].h,
    data: new Float32Array(gaussOrig[levels].data),
  };
  if (dynamicRangeCompression > 0.01) {
    const bd = baseG3.data;
    for (let i = 0; i < bd.length; i++) {
      const compressed = Math.pow(clamp(bd[i], 1e-4, 1.0), 0.85);
      bd[i] = (1.0 - dynamicRangeCompression) * bd[i] + dynamicRangeCompression * compressed;
    }
  }

  // Collapse pyramid
  let cur: GrayBuffer = baseG3;
  for (let k = levels - 1; k >= 0; k--) {
    const band = outLap[k];
    const up = pyrUpGray(cur, band.w, band.h);
    const sum = new Float32Array(band.w * band.h);
    for (let i = 0; i < sum.length; i++) sum[i] = up.data[i] + band.data[i];
    cur = { w: band.w, h: band.h, data: sum };
  }

  const yOut = new Float32Array(n);
  for (let i = 0; i < n; i++) yOut[i] = clamp(Math.round(cur.data[i] * 255.0), 0, 255);
  return yCrCbToRGB(yOut, cr, cb, w, h);
}
