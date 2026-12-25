import {
  AUTO_STYLE_CONFIDENCE,
  DiagnosticsResult,
  PipelineConfig,
  SemanticBreakdown,
  StyleProfile,
} from '../types/purescale';
import {
  clamp,
  erodeGray,
  gaussianBlurGray,
  GrayBuffer,
  median,
  reflect101,
  resizeGrayArea,
  resizeRGB,
  RGBBuffer,
  rgbToGray,
  rgbToYCrCb,
} from './utils';

const MAX_ESTIMATE_DIM = 1024;

function cropForEstimation(gray: GrayBuffer, maxDim = MAX_ESTIMATE_DIM): GrayBuffer {
  const { w, h, data } = gray;
  if (Math.max(w, h) <= maxDim) return gray;
  const cw = Math.min(w, maxDim);
  const ch = Math.min(h, maxDim);
  const x0 = Math.floor((w - cw) / 2);
  const y0 = Math.floor((h - ch) / 2);
  const out = new Float32Array(cw * ch);
  for (let y = 0; y < ch; y++) {
    const srcStart = (y0 + y) * w + x0;
    out.set(data.subarray(srcStart, srcStart + cw), y * cw);
  }
  return { w: cw, h: ch, data: out };
}

function channelHaarMAD(ch: Float32Array, w: number, h: number): number {
  const hEven = h - (h % 2);
  const wEven = w - (w % 2);
  const rows = hEven >> 1;
  const cols = wEven >> 1;
  const n = rows * cols;
  if (n === 0) return 0;
  const hh1 = new Float32Array(n);
  let k = 0;
  for (let y = 0; y < hEven; y += 2) {
    const r0 = y * w;
    const r1 = (y + 1) * w;
    for (let x = 0; x < wEven; x += 2) {
      hh1[k++] = 0.5 * (ch[r0 + x] - ch[r0 + x + 1] - ch[r1 + x] + ch[r1 + x + 1]);
    }
  }
  const med = median(hh1);
  const absDev = new Float32Array(n);
  for (let i = 0; i < n; i++) absDev[i] = Math.abs(hh1[i] - med);
  return median(absDev) / 0.6745;
}

export function estimateWaveletNoiseMAD(grayIn: GrayBuffer): [number, string] {
  const gray = cropForEstimation(grayIn);
  if (gray.h < 2 || gray.w < 2) return [0, 'Clean'];
  const sigma = channelHaarMAD(gray.data, gray.w, gray.h);
  const cat = sigma < 2.0 ? 'Clean' : sigma < 5.0 ? 'Low' : sigma < 10.0 ? 'Moderate' : 'Heavy';
  return [Math.round(sigma * 100) / 100, cat];
}

export function estimateChromaWaveletNoiseMAD(rgb: RGBBuffer): [number, string] {
  if (rgb.h < 4 || rgb.w < 4) return [0, 'Clean'];
  const maxDim = 512;
  const small =
    Math.max(rgb.w, rgb.h) > maxDim
      ? resizeRGB(rgb, Math.max(1, Math.round((rgb.w * maxDim) / Math.max(rgb.w, rgb.h))), Math.max(1, Math.round((rgb.h * maxDim) / Math.max(rgb.w, rgb.h))))
      : rgb;
  const { cr, cb } = rgbToYCrCb(small);
  const sCr = channelHaarMAD(cr, small.w, small.h);
  const sCb = channelHaarMAD(cb, small.w, small.h);
  const sigma = Math.sqrt(0.5 * (sCr * sCr + sCb * sCb));
  const cat = sigma < 2.0 ? 'Clean' : sigma < 5.0 ? 'Low' : sigma < 10.0 ? 'Moderate' : 'Heavy';
  return [Math.round(sigma * 100) / 100, cat];
}

export function estimateOpticalBlur(grayIn: GrayBuffer, noiseSigma = 0): [number, string] {
  const gray = cropForEstimation(grayIn);
  const { w, h, data } = gray;
  if (h < 4 || w < 4) return [0, 'Sharp'];
  const n = w * h;
  const stride = n > 65536 ? Math.max(1, Math.floor(n / 65536)) : 1;
  const sampleCap = Math.ceil(n / stride);
  const absLapSample = new Float32Array(sampleCap);
  let sampleIdx = 0;
  let nextSampleAt = 0;
  let sum = 0;
  let sumSq = 0;

  for (let y = 0; y < h; y++) {
    const isBorderY = y === 0 || y === h - 1;
    const ym = (isBorderY ? reflect101(y - 1, h) : y - 1) * w;
    const y0 = y * w;
    const yp = (isBorderY ? reflect101(y + 1, h) : y + 1) * w;

    // x = 0
    {
      const xm = reflect101(-1, w);
      const v = data[ym] + data[y0 + xm] + data[y0 + 1] + data[yp] - 4 * data[y0];
      sum += v;
      sumSq += v * v;
      if (y0 >= nextSampleAt && sampleIdx < sampleCap) {
        absLapSample[sampleIdx++] = Math.abs(v);
        nextSampleAt += stride;
      }
    }

    // interior x = 1..w-2
    for (let x = 1; x < w - 1; x++) {
      const idx = y0 + x;
      const v = data[ym + x] + data[idx - 1] + data[idx + 1] + data[yp + x] - 4 * data[idx];
      sum += v;
      sumSq += v * v;
      if (idx >= nextSampleAt && sampleIdx < sampleCap) {
        absLapSample[sampleIdx++] = Math.abs(v);
        nextSampleAt += stride;
      }
    }

    // x = w - 1
    {
      const x = w - 1;
      const xp = reflect101(x + 1, w);
      const idx = y0 + x;
      const v = data[ym + x] + data[idx - 1] + data[y0 + xp] + data[yp + x] - 4 * data[idx];
      sum += v;
      sumSq += v * v;
      if (idx >= nextSampleAt && sampleIdx < sampleCap) {
        absLapSample[sampleIdx++] = Math.abs(v);
        nextSampleAt += stride;
      }
    }
  }

  const mean = sum / n;
  const rawLapVar = Math.max(0, sumSq / n - mean * mean);
  // 4-neighbor discrete Laplacian amplifies iid sensor noise by ~20*sigma^2; subtract it
  // so noisy soft/night photos are not falsely scored as sharp.
  const noiseLapVar = noiseSigma > 0 ? Math.min(rawLapVar * 0.85, 18.0 * noiseSigma * noiseSigma) : 0;
  const lapVar = Math.max(0, rawLapVar - noiseLapVar);
  const lapBlur = clamp(1.0 / (1.0 + Math.sqrt(lapVar / 1200.0)), 0, 1);

  const validSamples = absLapSample.subarray(0, sampleIdx);
  validSamples.sort();
  const k = Math.max(16, Math.floor(sampleIdx * 0.001));
  let topSum = 0;
  const start = Math.max(0, sampleIdx - k);
  const count = sampleIdx - start;
  for (let i = start; i < sampleIdx; i++) topSum += validSamples[i];
  const rawTopLap = count > 0 ? topSum / count : 0;
  const topLap = Math.max(0, rawTopLap - noiseSigma * 4.2);
  const edgeBlur = clamp(1.0 / (1.0 + Math.pow(topLap / 60.0, 1.4)), 0, 1);

  let blurScore = topLap > 15.0 ? Math.min(lapBlur, edgeBlur) : lapBlur;
  blurScore = Math.round(blurScore * 1000) / 1000;
  const cat = blurScore < 0.25 ? 'Sharp' : blurScore < 0.45 ? 'Acceptable' : blurScore < 0.7 ? 'Soft' : 'Blurred';
  return [blurScore, cat];
}

export function estimateDynamicRangeEntropy(gray: GrayBuffer): [number, number, number, number, number] {
  const { data } = gray;
  const n = data.length;
  const hist = new Float64Array(256);
  let shadowCnt = 0;
  let highCnt = 0;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const v = clamp(Math.round(data[i]), 0, 255);
    hist[v]++;
    if (v < 5) shadowCnt++;
    if (v > 250) highCnt++;
    sum += v;
  }

  let entropy = 0;
  for (let i = 0; i < 256; i++) {
    if (hist[i] > 0) {
      const p = hist[i] / (n + 1e-12);
      entropy -= p * Math.log2(p);
    }
  }

  const cum = new Float64Array(256);
  cum[0] = hist[0];
  for (let i = 1; i < 256; i++) cum[i] = cum[i - 1] + hist[i];

  const orderStat = (k: number): number => {
    const target = k + 1;
    let lo = 0, hi = 255;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cum[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  };
  const percentile = (q: number): number => {
    const pos = (n - 1) * (q / 100.0);
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, n - 1);
    const frac = pos - lo;
    const vLo = orderStat(lo);
    const vHi = orderStat(hi);
    return vLo + (vHi - vLo) * frac;
  };

  const dynRange = Math.round(percentile(99.0) - percentile(1.0));
  const shadowClip = Math.round(((shadowCnt / n) * 100.0) * 100) / 100;
  const highClip = Math.round(((highCnt / n) * 100.0) * 100) / 100;
  const meanLum = Math.round((sum / n) * 10) / 10;
  return [Math.round(entropy * 100) / 100, dynRange, shadowClip, highClip, meanLum];
}

export function estimateShadesOfGrayIlluminant(rgb: RGBBuffer, p = 6): [number, number, string] {
  const maxDim = 256;
  const small =
    Math.max(rgb.w, rgb.h) > maxDim
      ? resizeRGB(rgb, Math.max(1, Math.round((rgb.w * maxDim) / Math.max(rgb.w, rgb.h))), Math.max(1, Math.round((rgb.h * maxDim) / Math.max(rgb.w, rgb.h))))
      : rgb;
  const d = small.data;
  const n = small.w * small.h;
  let sr = 0, sg = 0, sb = 0;
  let valid = 0;
  let satSum = 0;
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const r = d[s];
    const g = d[s + 1];
    const b = d[s + 2];
    const mx = Math.max(r, g, b);
    const mi = Math.min(r, g, b);
    const sat = mx > 1 ? (mx - mi) / mx : 0;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    satSum += sat;
    // Skip crushed shadows, blown highlights & strongly stylized/monochromatic backdrops
    if (lum < 14 || lum > 246 || sat > 0.72) continue;
    sr += Math.pow(r / 255.0 + 1e-5, p);
    sg += Math.pow(g / 255.0 + 1e-5, p);
    sb += Math.pow(b / 255.0 + 1e-5, p);
    valid++;
  }

  const meanSat = satSum / Math.max(1, n);
  // Pure monochrome or heavily stylized single-hue frames should stay neutral
  if (meanSat < 0.04 || valid < n * 0.15) {
    return [0, 0, 'Neutral'];
  }

  const ir = Math.pow(sr / valid, 1 / p);
  const ig = Math.pow(sg / valid, 1 / p);
  const ib = Math.pow(sb / valid, 1 / p);
  const norm = Math.sqrt(ir * ir + ig * ig + ib * ib) + 1e-6;
  const er = ir / norm;
  const eg = ig / norm;
  const eb = ib / norm;

  const rbRatio = er / (eb + 1e-5);
  const gmRatio = eg / ((er + eb) * 0.5 + 1e-5);

  let tempOffset = 0;
  let tintOffset = 0;
  let castName = 'Neutral';

  if (rbRatio > 1.15) {
    castName = 'Warm';
    tempOffset = Math.round(clamp(-1 * (rbRatio - 1.0) * 35, -50, -5));
  } else if (rbRatio < 0.85) {
    castName = 'Cool';
    tempOffset = Math.round(clamp((1.0 - rbRatio) * 35, 5, 50));
  } else if (gmRatio > 1.15) {
    castName = 'Green';
  } else if (gmRatio < 0.85) {
    castName = 'Magenta';
  }

  if (gmRatio > 1.08) {
    tintOffset = Math.round(clamp((gmRatio - 1.0) * 45.0, 5, 40));
    if (castName === 'Neutral') castName = 'Green';
  } else if (gmRatio < 0.92) {
    tintOffset = Math.round(clamp(-1 * (1.0 - gmRatio) * 45.0, -40, -5));
    if (castName === 'Neutral') castName = 'Magenta';
  }

  return [tempOffset, tintOffset, castName];
}

export function estimateSpatialLightingGeometry(gray: GrayBuffer): [number, boolean] {
  if (gray.h < 16 || gray.w < 16) return [1.0, false];
  const maxDim = 160;
  const small =
    Math.max(gray.w, gray.h) > maxDim
      ? resizeGrayArea(gray, Math.max(1, Math.round((gray.w * maxDim) / Math.max(gray.w, gray.h))), Math.max(1, Math.round((gray.h * maxDim) / Math.max(gray.w, gray.h))))
      : gray;
  const { w, h, data } = small;
  const y1 = Math.floor(h * 0.25);
  const y2 = Math.floor(h * 0.75);
  const x1 = Math.floor(w * 0.25);
  const x2 = Math.floor(w * 0.75);

  let cSum = 0, cCnt = 0;
  let pSum = 0, pCnt = 0;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const v = data[row + x];
      if (y >= y1 && y < y2 && x >= x1 && x < x2) {
        cSum += v;
        cCnt++;
      } else {
        pSum += v;
        pCnt++;
      }
    }
  }
  const meanCenter = cCnt > 0 ? cSum / cCnt : 128;
  const meanPeriph = pCnt > 0 ? pSum / pCnt : meanCenter;
  const ratio = Math.round(clamp((meanPeriph + 1.0) / (meanCenter + 1.0), 0.1, 10.0) * 100) / 100;
  const isBacklit = ratio >= 1.65 && meanCenter < 95.0 && meanPeriph > 130.0;
  return [ratio, isBacklit];
}

export function estimateJpegBlocking(gray: GrayBuffer): [number, boolean] {
  const { w, h, data } = gray;
  if (h < 32 || w < 32) return [1.0, false];
  const h8 = Math.floor(h / 8) * 8;
  const w8 = Math.floor(w / 8) * 8;
  let bxSum = 0, bxCnt = 0;
  let ixSum = 0, ixCnt = 0;
  let bySum = 0, byCnt = 0;
  let iySum = 0, iyCnt = 0;

  for (let y = 0; y < h8; y++) {
    const row = y * w;
    for (let x = 8; x < w8; x += 8) {
      bxSum += Math.abs(data[row + x] - data[row + x - 1]);
      bxCnt++;
    }
    for (let x = 4; x < w8 - 4; x += 8) {
      ixSum += Math.abs(data[row + x] - data[row + x - 1]);
      ixCnt++;
    }
  }

  for (let y = 8; y < h8; y += 8) {
    const rCurr = y * w;
    const rPrev = (y - 1) * w;
    for (let x = 0; x < w8; x++) {
      bySum += Math.abs(data[rCurr + x] - data[rPrev + x]);
      byCnt++;
    }
  }
  for (let y = 4; y < h8 - 4; y += 8) {
    const rCurr = y * w;
    const rPrev = (y - 1) * w;
    for (let x = 0; x < w8; x++) {
      iySum += Math.abs(data[rCurr + x] - data[rPrev + x]);
      iyCnt++;
    }
  }

  const meanBx = bxCnt > 0 ? bxSum / bxCnt : 0;
  const meanIx = ixCnt > 0 ? ixSum / ixCnt : 0;
  const meanBy = byCnt > 0 ? bySum / byCnt : 0;
  const meanIy = iyCnt > 0 ? iySum / iyCnt : 0;
  const scoreX = (meanBx + 1e-4) / (meanIx + 1e-4);
  const scoreY = (meanBy + 1e-4) / (meanIy + 1e-4);
  const score = Math.round(clamp(0.5 * (scoreX + scoreY), 0.5, 5.0) * 1000) / 1000;
  const meanB = 0.5 * (meanBx + meanBy);
  return [score, score > 1.24 && meanB > 1.8];
}

export function estimateAtmosphericHaze(rgb: RGBBuffer): [number, boolean] {
  const maxDim = 320;
  const small =
    Math.max(rgb.w, rgb.h) > maxDim
      ? resizeRGB(rgb, Math.max(1, Math.round((rgb.w * maxDim) / Math.max(rgb.w, rgb.h))), Math.max(1, Math.round((rgb.h * maxDim) / Math.max(rgb.w, rgb.h))))
      : rgb;
  const n = small.w * small.h;
  const dark = new Float32Array(n);
  const d = small.data;
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const mn = Math.min(d[s], d[s + 1], d[s + 2]);
    dark[i] = mn / 255.0;
  }
  const eroded = erodeGray(dark, small.w, small.h, 7);
  const hazeIndex = Math.round(clamp(median(eroded), 0, 1) * 1000) / 1000;
  return [hazeIndex, hazeIndex > 0.18];
}

interface ContentStyleAnalysis {
  style: StyleProfile;
  confidence: number;
  edgeToTexture: number;
  gradientSmoothness: number;
}

function classifyContentStyleWithCues(rgb: RGBBuffer): ContentStyleAnalysis {
  if (rgb.h < 8 || rgb.w < 8) {
    return { style: 'photo', confidence: 0.5, edgeToTexture: 0.3, gradientSmoothness: 0.25 };
  }

  // 1) Macro pass (<=256px) for 5-bit palette compactness, chromaticity & tone concentration
  const maxMacro = 256;
  const maxDim = Math.max(rgb.w, rgb.h);
  const macro =
    maxDim > maxMacro
      ? resizeRGB(
          rgb,
          Math.max(8, Math.round((rgb.w * maxMacro) / maxDim)),
          Math.max(8, Math.round((rgb.h * maxMacro) / maxDim))
        )
      : rgb;

  const mn = macro.w * macro.h;
  const md = macro.data;
  const palette5 = new Map<number, number>();
  const grayHist16 = new Float64Array(16);
  let chromaticCnt = 0;
  let vividCnt = 0;
  let satSum = 0;
  let paperWhiteCnt = 0;
  let inkBlackCnt = 0;
  let nearGrayCnt = 0;
  let midGrayCnt = 0;

  for (let i = 0; i < mn; i++) {
    const s = i * 3;
    const r = clamp(md[s], 0, 255);
    const g = clamp(md[s + 1], 0, 255);
    const b = clamp(md[s + 2], 0, 255);
    const mx = Math.max(r, g, b);
    const mi = Math.min(r, g, b);
    const chroma = mx - mi;
    const sat = mx > 1 ? chroma / mx : 0;
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    satSum += sat;

    if (chroma > 20 && sat > 0.10) chromaticCnt++;
    if (chroma > 48 && sat > 0.30) vividCnt++;
    if (chroma <= 22) {
      nearGrayCnt++;
      if (lum >= 218) paperWhiteCnt++;
      else if (lum <= 42) inkBlackCnt++;
      else if (lum >= 70 && lum <= 195) midGrayCnt++;
    }

    const r5 = (Math.floor(r) >> 3) & 31;
    const g5 = (Math.floor(g) >> 3) & 31;
    const b5 = (Math.floor(b) >> 3) & 31;
    const key = (r5 << 10) | (g5 << 5) | b5;
    palette5.set(key, (palette5.get(key) ?? 0) + 1);
    grayHist16[clamp(Math.floor(lum) >> 4, 0, 15)]++;
  }

  const chromaticFrac = chromaticCnt / mn;
  const vividFrac = vividCnt / mn;
  const meanSat = satSum / mn;
  const nearGrayFrac = nearGrayCnt / mn;
  const extremesFrac = (paperWhiteCnt + inkBlackCnt) / mn;
  const midGrayFrac = midGrayCnt / mn;

  const counts = Array.from(palette5.values()).sort((a, b) => b - a);
  if (counts.length === 0) {
    return { style: 'photo', confidence: 0.5, edgeToTexture: 0.3, gradientSmoothness: 0.25 };
  }
  let run80 = 0;
  let binsFor80 = counts.length;
  let top16Sum = 0;
  const top16Lim = Math.min(16, counts.length);
  for (let i = 0; i < top16Lim; i++) top16Sum += counts[i];
  for (let i = 0; i < counts.length; i++) {
    run80 += counts[i];
    if (run80 / mn >= 0.80) {
      binsFor80 = i + 1;
      break;
    }
  }
  const top16Share = top16Sum / mn;

  const sortedGray = Array.from(grayHist16).sort((a, b) => b - a);
  const top3GrayShare = (sortedGray[0] + sortedGray[1] + sortedGray[2]) / mn;

  // 2) Native 1:1 stratified crop pass preserves 1px halftone dots, ink ridges & flat plateaus
  const tiles: [number, number, number, number][] = [];
  const tw = Math.min(96, rgb.w);
  const th = Math.min(96, rgb.h);
  if (rgb.w <= 160 && rgb.h <= 160) {
    tiles.push([0, 0, rgb.w, rgb.h]);
  } else {
    const cx = Math.floor((rgb.w - tw) / 2);
    const cy = Math.floor((rgb.h - th) / 2);
    const qx1 = Math.floor((rgb.w - tw) * 0.2);
    const qy1 = Math.floor((rgb.h - th) * 0.2);
    const qx2 = Math.floor((rgb.w - tw) * 0.8);
    const qy2 = Math.floor((rgb.h - th) * 0.8);
    tiles.push(
      [cx, cy, tw, th],
      [qx1, qy1, tw, th],
      [qx2, qy1, tw, th],
      [qx1, qy2, tw, th],
      [qx2, qy2, tw, th]
    );
  }

  let totalAdj = 0;
  let plateauCnt = 0;
  let flatColorCnt = 0;
  let midGradCnt = 0;
  let sharpEdgeCnt = 0;
  let interiorCnt = 0;
  let inkRidgeCnt = 0;
  let whiteRidgeCnt = 0;
  let screentoneCnt = 0;

  const rd = rgb.data;
  const rw = rgb.w;
  const lumAt = (x: number, y: number): number => {
    const idx = (y * rw + x) * 3;
    return 0.299 * rd[idx] + 0.587 * rd[idx + 1] + 0.114 * rd[idx + 2];
  };
  const chromaAt = (x: number, y: number): number => {
    const idx = (y * rw + x) * 3;
    const r = rd[idx];
    const g = rd[idx + 1];
    const b = rd[idx + 2];
    return Math.max(r, g, b) - Math.min(r, g, b);
  };

  for (const [x0, y0, w, h] of tiles) {
    if (w < 6 || h < 6) continue;
    for (let y = y0; y < y0 + h - 1; y++) {
      for (let x = x0; x < x0 + w - 1; x++) {
        const idx = (y * rw + x) * 3;
        const idxR = idx + 3;
        const idxD = idx + rw * 3;
        const r = rd[idx];
        const g = rd[idx + 1];
        const b = rd[idx + 2];
        const yC = 0.299 * r + 0.587 * g + 0.114 * b;
        const yR = 0.299 * rd[idxR] + 0.587 * rd[idxR + 1] + 0.114 * rd[idxR + 2];
        const yD = 0.299 * rd[idxD] + 0.587 * rd[idxD + 1] + 0.114 * rd[idxD + 2];
        const d1 = Math.max(Math.abs(yC - yR), Math.abs(yC - yD));
        totalAdj++;
        if (d1 <= 1.2) plateauCnt++;
        if (d1 <= 3.5 && Math.max(r, g, b) - Math.min(r, g, b) > 18) flatColorCnt++;
        if (d1 >= 6 && d1 <= 22) midGradCnt++;
        if (d1 >= 40) sharpEdgeCnt++;

        if (x >= x0 + 3 && x < x0 + w - 3 && y >= y0 + 3 && y < y0 + h - 3) {
          interiorCnt++;
          const lL1 = lumAt(x - 1, y);
          const lR1 = lumAt(x + 1, y);
          const lU1 = lumAt(x, y - 1);
          const lD1 = lumAt(x, y + 1);
          const lL2 = lumAt(x - 2, y);
          const lR2 = lumAt(x + 2, y);
          const lU2 = lumAt(x, y - 2);
          const lD2 = lumAt(x, y + 2);
          const lL3 = lumAt(x - 3, y);
          const lR3 = lumAt(x + 3, y);
          const lU3 = lumAt(x, y - 3);
          const lD3 = lumAt(x, y + 3);

          // 1..3px dark ink valley ridge with orthogonal continuity (filters out foliage/grain speckle)
          if (yC < 95) {
            const alongV = Math.max(Math.abs(yC - lU1), Math.abs(yC - lD1));
            const alongH = Math.max(Math.abs(yC - lL1), Math.abs(yC - lR1));
            const hValley =
              Math.max(lL1, lL2, lL3) - yC > 38 &&
              Math.max(lR1, lR2, lR3) - yC > 38 &&
              alongV < 18;
            const vValley =
              Math.max(lU1, lU2, lU3) - yC > 38 &&
              Math.max(lD1, lD2, lD3) - yC > 38 &&
              alongH < 18;
            if (hValley || vValley) inkRidgeCnt++;
          } else if (yC > 185) {
            // White speedline / highlight ridge on dark manga panels
            const alongV = Math.max(Math.abs(yC - lU1), Math.abs(yC - lD1));
            const alongH = Math.max(Math.abs(yC - lL1), Math.abs(yC - lR1));
            const hPeak =
              yC - Math.min(lL1, lL2, lL3) > 55 &&
              yC - Math.min(lR1, lR2, lR3) > 55 &&
              alongV < 18;
            const vPeak =
              yC - Math.min(lU1, lU2, lU3) > 55 &&
              yC - Math.min(lD1, lD2, lD3) > 55 &&
              alongH < 18;
            if (hPeak || vPeak) whiteRidgeCnt++;
          }

          // Achromatic halftone screentone oscillation (alternating 1-2px bright/dark dots)
          if (chromaAt(x, y) <= 24) {
            const oscH = (yC - lL1) * (lR1 - yC);
            const oscV = (yC - lU1) * (lD1 - yC);
            if (oscH < -750 || oscV < -750) screentoneCnt++;
          }
        }
      }
    }
  }

  const plateauFrac = totalAdj > 0 ? plateauCnt / totalAdj : 0;
  const flatColorFrac = totalAdj > 0 ? flatColorCnt / totalAdj : 0;
  const midGradFrac = totalAdj > 0 ? midGradCnt / totalAdj : 0;
  const sharpEdgeFrac = totalAdj > 0 ? sharpEdgeCnt / totalAdj : 0;
  const inkRidgeFrac = interiorCnt > 0 ? inkRidgeCnt / interiorCnt : 0;
  const whiteRidgeFrac = interiorCnt > 0 ? whiteRidgeCnt / interiorCnt : 0;
  const screentoneFrac = interiorCnt > 0 ? screentoneCnt / interiorCnt : 0;
  const edgeToTex = sharpEdgeFrac / (midGradFrac + 0.015);
  const compactPalette = clamp((160 - binsFor80) / 145, 0, 1);

  // 3) Evidence fusion + temperature softmax for calibrated [0..1] confidence
  const isMono = chromaticFrac < 0.045;
  const isColor = chromaticFrac >= 0.09;
  const hasInk = clamp((inkRidgeFrac - 0.002) / 0.014, 0, 1);
  const hasWhiteInk = clamp((whiteRidgeFrac - 0.002) / 0.016, 0, 1);
  const hasAnyInk = Math.max(hasInk, hasWhiteInk * 0.85);
  const hasScreentone = clamp((screentoneFrac - 0.006) / 0.035, 0, 1);
  const mangaDrawCue = Math.max(hasAnyInk, hasScreentone, clamp((edgeToTex - 0.8) / 1.4, 0, 1) * 0.85);
  // Require actual cel cues (ink ridge, sharp edge ratio, or strong flat plateaus) so bokeh photos stay Photo
  const celCue = Math.max(
    hasInk * 1.1,
    clamp((edgeToTex - 0.55) / 1.05, 0, 1),
    clamp((plateauFrac - 0.42) / 0.30, 0, 1)
  );

  let mangaScore = -1.2;
  mangaScore += isMono ? 2.1 : chromaticFrac < 0.08 ? 0.5 : -3.8 * clamp((chromaticFrac - 0.06) / 0.14, 0, 1);
  mangaScore +=
    mangaDrawCue *
    (2.6 * clamp((extremesFrac - 0.25) / 0.50, 0, 1) + 1.4 * clamp((top3GrayShare - 0.45) / 0.40, 0, 1));
  mangaScore += hasScreentone * 2.8;
  mangaScore += hasAnyInk * 2.2;
  mangaScore += mangaDrawCue * clamp((edgeToTex - 0.7) / 1.4, 0, 1) * 1.6;
  mangaScore += 1 - nearGrayFrac < 0.05 ? 0.4 : -0.8;
  if (mangaDrawCue < 0.15) mangaScore -= 2.4;
  if (midGradFrac > 0.28 && hasScreentone < 0.1 && hasAnyInk < 0.1) mangaScore -= 2.0;

  let animeScore = -0.6;
  animeScore += isColor ? 1.3 : chromaticFrac > 0.05 ? 0.4 : -2.6;
  animeScore += celCue * (1.8 * compactPalette + 1.4 * clamp((top16Share - 0.30) / 0.45, 0, 1));
  animeScore += hasInk * 2.5;
  animeScore += celCue * clamp((flatColorFrac - 0.22) / 0.35, 0, 1) * 2.1;
  animeScore += clamp((plateauFrac - 0.32) / 0.38, 0, 1) * 1.3;
  animeScore += clamp((edgeToTex - 0.45) / 1.1, 0, 1) * 1.5;
  animeScore += clamp((vividFrac - 0.12) / 0.35, 0, 1) * 0.55 * celCue;
  if (celCue < 0.18) animeScore -= 2.5;
  if (midGradFrac > 0.35 && hasInk < 0.1 && plateauFrac < 0.35) animeScore -= 1.8;

  let photoScore = 0.65;
  photoScore += clamp((midGradFrac - 0.08) / 0.28, 0, 1) * 2.2;
  photoScore += (1 - compactPalette) * 1.7;
  photoScore += clamp((1 - top16Share - 0.40) / 0.40, 0, 1) * 1.2;
  photoScore -= hasScreentone * 2.6;
  photoScore -= hasAnyInk * 2.0;
  photoScore -= celCue * clamp((flatColorFrac - 0.32) / 0.35, 0, 1) * 1.6;
  photoScore -= clamp((edgeToTex - 0.9) / 1.5, 0, 1) * 1.2;
  if (isMono && hasScreentone < 0.12 && hasAnyInk < 0.15) photoScore += 2.2;
  if (meanSat < 0.08 && midGrayFrac > 0.25 && hasScreentone < 0.12) photoScore += 1.4;
  if (celCue < 0.12 && hasScreentone < 0.1) photoScore += 0.9;

  const temp = 1.05;
  const maxS = Math.max(photoScore, animeScore, mangaScore);
  const eP = Math.exp((photoScore - maxS) / temp);
  const eA = Math.exp((animeScore - maxS) / temp);
  const eM = Math.exp((mangaScore - maxS) / temp);
  const Z = eP + eA + eM;
  const probs: [StyleProfile, number][] = [
    ['photo', eP / Z],
    ['anime', eA / Z],
    ['manga', eM / Z],
  ];
  probs.sort((a, b) => b[1] - a[1]);

  return {
    style: probs[0][0],
    confidence: Math.round(probs[0][1] * 1000) / 1000,
    edgeToTexture: Math.round(edgeToTex * 1000) / 1000,
    gradientSmoothness: Math.round(midGradFrac * 1000) / 1000,
  };
}

export function classifyContentStyle(rgb: RGBBuffer): [StyleProfile, number] {
  const res = classifyContentStyleWithCues(rgb);
  return [res.style, res.confidence];
}

export function autoTuneParameters(diag: DiagnosticsResult): Partial<PipelineConfig> {
  const params: Partial<PipelineConfig> = {};
  const explanations: string[] = [];
  const style: StyleProfile =
    diag.style_confidence >= AUTO_STYLE_CONFIDENCE ? diag.suggested_style : 'photo';
  const skinShare = diag.semantic_breakdown.skin ?? 0;
  const skyShare = diag.semantic_breakdown.sky ?? 0;
  const foliageShare = diag.semantic_breakdown.foliage ?? 0;
  const shadowShare = diag.semantic_breakdown.shadow ?? 0;
  const structureShare = diag.semantic_breakdown.structure ?? 0;
  const lumaNoise = diag.noise_sigma;
  const chromaNoise = diag.chroma_noise_sigma;
  const effectiveNoise = Math.max(lumaNoise, chromaNoise * 0.78);
  const chromaDominant = chromaNoise >= 4.0 && chromaNoise > lumaNoise * 1.18;
  const isSoftOrBlurred = diag.blur_score >= 0.46 || diag.fish_sharpness < 4.5;
  const isCrispDetailed = diag.fish_sharpness >= 6.8 && diag.blur_score < 0.36;
  const edgeToTex = diag.edge_to_texture ?? 0.3;
  const gradSmooth = diag.gradient_smoothness ?? 0.25;

  // Cap intensity to avoid ringing on sharp edges or blurring soft detail
  const applyBlurGuard = (rawIntensity: number, maxCrisp = 32): number => {
    let val = rawIntensity;
    if (isSoftOrBlurred && effectiveNoise < 7.0) {
      val *= 0.72;
    } else if (isCrispDetailed && effectiveNoise < 5.5) {
      val = Math.min(val, maxCrisp);
    }
    return Math.round(clamp(val, 16, effectiveNoise >= 11.0 ? 84 : 70));
  };

  // Always reset pyramid & tone flags so prior presets never leak stale values
  params.enable_pyramid = true;
  params.pyramid_dynamic_range = 0.0;
  params.tone_transform = 'standard';
  params.agx_punch = 1.0;

  // Manga: protect monochrome ink lines, speech bubbles & halftone screentones
  if (style === 'manga') {
    params.style_profile = 'manga';
    params.enable_contrast = false;
    params.contrast_boost = 1.0;
    params.enable_local_tone = false;
    params.enable_dehaze = false;
    params.dehaze_strength = 0.0;
    params.enable_semantic_guidance = false;
    params.color_temperature = 0;
    params.color_tint = 0;
    params.vibrance_boost = 1.0;
    params.portrait_smooth = 0;
    params.eye_clarity = 1.0;
    params.brightness_shift = 0;
    params.enable_zero_dce = false;
    params.sharpen_method = 'cas';
    params.pyramid_method = 'band';
    params.pyramid_micro_texture = 1.0;
    params.pyramid_structure_boost = diag.blur_score > 0.4 ? 1.15 : 1.08;
    params.sharpen_strength = diag.blur_score > 0.45 ? 0.95 : 0.75;
    params.deblur_strength = diag.blur_score > 0.55 && lumaNoise < 6 ? 15 : 0;

    explanations.push(`Manga detected (${Math.round(diag.style_confidence * 100)}%): preserving ink lines and halftone screentones.`);
    if (diag.jpeg_blocking_detected) {
      params.depixel_strength = Math.round(clamp((diag.jpeg_blocking_score - 1.15) * 90, 25, 65));
      explanations.push(`JPEG blocking (${diag.jpeg_blocking_score.toFixed(2)}): added light anti-aliasing (${params.depixel_strength}).`);
    } else {
      params.depixel_strength = 0;
    }

    if (lumaNoise <= 5.0 && chromaNoise < 4.5 && !diag.jpeg_blocking_detected) {
      params.enable_denoise = false;
      params.denoise_method = 'swf';
      params.denoise_intensity = 10;
    } else if ((diag.jpeg_blocking_detected || edgeToTex >= 0.55) && lumaNoise <= 8.5 && !chromaDominant) {
      params.enable_denoise = true;
      params.denoise_method = 'swf';
      params.denoise_intensity = applyBlurGuard(16 + effectiveNoise * 2.4, 30);
      explanations.push(`Ink/blocking edges (σ ${lumaNoise.toFixed(1)}): SWF half-window cleanup (${params.denoise_intensity}) protects lines & screentones.`);
    } else {
      params.enable_denoise = true;
      params.denoise_method = 'bayes';
      params.denoise_intensity = applyBlurGuard(20 + effectiveNoise * 2.5, 36);
      explanations.push(`Scanned grain (σ ${lumaNoise.toFixed(1)}): BayesShrink cleanup (${params.denoise_intensity}).`);
    }

    diag.explanations = explanations;
    return params;
  }

  // Anime / Illustration: preserve flat cel fills, sharp ink outlines & palette fidelity
  if (style === 'anime') {
    params.style_profile = 'anime';
    params.color_space = 'okhsl';
    params.portrait_smooth = 0;
    params.eye_clarity = 1.0;
    params.enable_dehaze = false;
    params.dehaze_strength = 0.0;
    params.enable_local_tone = false;
    params.enable_semantic_guidance = false;
    params.enable_zero_dce = false;
    params.brightness_shift = diag.mean_luminance < 65 && diag.entropy < 6.4
      ? Math.round(clamp((65 - diag.mean_luminance) * 0.18, 2, 8))
      : 0;
    params.enable_contrast = diag.dynamic_range < 165;
    params.contrast_boost = diag.dynamic_range < 165 ? 1.4 : 1.25;
    params.vibrance_boost = 1.08;
    // Gently damp illuminant correction so stylized palettes are not washed out
    params.color_temperature = Math.round(clamp(diag.color_cast_kelvin * 0.35, -10, 10));
    params.color_tint = Math.round(clamp(diag.color_tint_offset * 0.35, -10, 10));
    params.sharpen_method = 'rcas';
    params.pyramid_method = 'band';
    params.pyramid_micro_texture = 1.05;
    params.pyramid_structure_boost = diag.blur_score > 0.4 ? 1.22 : 1.15;
    params.sharpen_strength = lumaNoise > 6 ? 0.7 : diag.blur_score > 0.45 ? 1.05 : 0.85;
    params.deblur_strength = diag.blur_score > 0.5 && lumaNoise < 5 ? 18 : 0;

    explanations.push(`Anime/illustration detected (${Math.round(diag.style_confidence * 100)}%): keeping cel fills smooth and lineart crisp.`);
    if (diag.jpeg_blocking_detected) {
      params.depixel_strength = Math.round(clamp((diag.jpeg_blocking_score - 1.15) * 100, 30, 70));
      explanations.push(`Compression blocking (${diag.jpeg_blocking_score.toFixed(2)}): added depixel smoothing (${params.depixel_strength}).`);
    } else {
      params.depixel_strength = 0;
    }

    if (effectiveNoise < 2.3) {
      params.enable_denoise = false;
      params.denoise_method = edgeToTex >= 0.45 ? 'swf' : 'swgf';
      params.denoise_intensity = 15;
    } else if (chromaDominant || effectiveNoise >= 7.0) {
      params.enable_denoise = true;
      params.denoise_method = 'bayes';
      params.denoise_intensity = applyBlurGuard(28 + effectiveNoise * 3.8, 42);
      explanations.push(`Heavy/chroma noise (σ ${lumaNoise.toFixed(1)}/${chromaNoise.toFixed(1)}): BayesShrink cleanup (${params.denoise_intensity}).`);
    } else if (edgeToTex >= 0.42 || diag.jpeg_blocking_detected || gradSmooth < 0.22) {
      params.enable_denoise = true;
      params.denoise_method = 'swf';
      params.denoise_intensity = applyBlurGuard(18 + effectiveNoise * 3.2, 30);
      explanations.push(`Crisp cel lineart (σ ${effectiveNoise.toFixed(1)}): SWF half-window denoise (${params.denoise_intensity}) avoids line blur.`);
    } else {
      params.enable_denoise = true;
      params.denoise_method = 'swgf';
      params.denoise_intensity = applyBlurGuard(20 + effectiveNoise * 3.4, 32);
      explanations.push(`Shaded illustration gradients (σ ${effectiveNoise.toFixed(1)}): SWGF guided denoise (${params.denoise_intensity}).`);
    }

    diag.explanations = explanations;
    return params;
  }

  // Photo: full physical restoration + semantic skin/sky/foliage awareness
  params.style_profile = 'photo';
  const hasRichSemantics = skinShare >= 0.08 || skyShare >= 0.14 || foliageShare >= 0.16;
  params.enable_semantic_guidance = hasRichSemantics;

  const cleanBypass =
    effectiveNoise < 2.0 ||
    (effectiveNoise < 2.5 && isCrispDetailed && !diag.jpeg_blocking_detected && chromaNoise < 3.0);

  if (cleanBypass) {
    params.enable_denoise = false;
    params.denoise_method = edgeToTex >= 0.55 ? 'swf' : 'swgf';
    params.denoise_intensity = 15;
    explanations.push(`Clean signal (σ ${lumaNoise.toFixed(1)}): bypassed denoiser to retain micro-texture.`);
  } else {
    // Score SWF, SWGF, and BayesShrink against noise character, edge sharpness & tonal gradients
    let scoreBayes = 0;
    if (chromaDominant) scoreBayes += 3.4;
    else if (chromaNoise >= 5.0) scoreBayes += 1.8;
    if (lumaNoise >= 7.2) scoreBayes += 3.0;
    else if (lumaNoise >= 5.5) scoreBayes += 1.6;
    if (foliageShare >= 0.14 || (isCrispDetailed && gradSmooth >= 0.16 && edgeToTex < 0.6)) scoreBayes += 1.4;
    if (effectiveNoise < 4.0 && !chromaDominant) scoreBayes -= 1.8;
    if (isSoftOrBlurred && lumaNoise < 6.0) scoreBayes -= 1.5;

    let scoreSwf = 0;
    if (edgeToTex >= 0.55) scoreSwf += 2.6;
    if (structureShare >= 0.18 && gradSmooth < 0.22) scoreSwf += 1.5;
    if (diag.jpeg_blocking_detected && diag.blur_score < 0.44 && !chromaDominant) scoreSwf += 1.7;
    if (gradSmooth < 0.17 && diag.fish_sharpness >= 5.5) scoreSwf += 1.1;
    if (skinShare >= 0.06 || skyShare >= 0.12) scoreSwf -= 1.6;
    if (gradSmooth >= 0.26) scoreSwf -= 1.4;
    if (effectiveNoise >= 7.2 || chromaDominant) scoreSwf -= 2.6;

    let scoreSwgf = 0;
    if (skinShare >= 0.06 || skyShare >= 0.12) scoreSwgf += 2.5;
    if (gradSmooth >= 0.20) scoreSwgf += 1.8;
    if (diag.blur_score >= 0.38 && effectiveNoise < 7.0) scoreSwgf += 1.4;
    if (effectiveNoise >= 2.0 && effectiveNoise < 5.2 && !chromaDominant) scoreSwgf += 0.9;
    if (edgeToTex >= 0.72 && gradSmooth < 0.16) scoreSwgf -= 1.1;
    if (effectiveNoise >= 7.5 || chromaDominant) scoreSwgf -= 2.4;

    params.enable_denoise = true;
    if (scoreBayes >= scoreSwf && scoreBayes >= scoreSwgf) {
      params.denoise_method = 'bayes';
      const baseInt = chromaDominant
        ? 28 + chromaNoise * 3.2
        : 24 + effectiveNoise * 4.2;
      params.denoise_intensity = applyBlurGuard(baseInt, 38);
      const reason = chromaDominant
        ? `Color speckle (chroma σ ${chromaNoise.toFixed(1)})`
        : foliageShare >= 0.14 || isCrispDetailed
          ? `Textured grain (σ ${lumaNoise.toFixed(1)})`
          : `High-ISO noise (σ ${effectiveNoise.toFixed(1)})`;
      explanations.push(`${reason}: YCrCb BayesShrink denoise (${params.denoise_intensity}) protects fine detail.`);
    } else if (scoreSwf > scoreSwgf) {
      params.denoise_method = 'swf';
      params.denoise_intensity = applyBlurGuard(18 + effectiveNoise * 3.0, 30);
      const reason = diag.jpeg_blocking_detected
        ? `Edge blocking (σ ${effectiveNoise.toFixed(1)})`
        : `Crisp edges & structure (σ ${effectiveNoise.toFixed(1)})`;
      explanations.push(`${reason}: SWF half-window denoise (${params.denoise_intensity}) prevents edge blur.`);
    } else {
      params.denoise_method = 'swgf';
      params.denoise_intensity = applyBlurGuard(18 + effectiveNoise * 3.2, 32);
      const reason = skinShare >= 0.06 || skyShare >= 0.12
        ? `Skin/sky gradients (σ ${effectiveNoise.toFixed(1)})`
        : isSoftOrBlurred
          ? `Soft-focus tones (σ ${effectiveNoise.toFixed(1)})`
          : `Smooth tonal gradients (σ ${effectiveNoise.toFixed(1)})`;
      explanations.push(`${reason}: SWGF guided denoise (${params.denoise_intensity}) preserves shading.`);
    }
  }

  let baseSharpen = 1.05;
  let basePyramidDetail = 1.1;
  params.sharpen_method = 'rcas';
  const highDistortion = diag.piqe_score >= 52.0;
  if (diag.noise_sigma > 7.0 || diag.jpeg_blocking_detected || highDistortion) {
    baseSharpen = diag.jpeg_blocking_detected ? 0.76 : highDistortion ? 0.84 : 0.8;
    basePyramidDetail = diag.jpeg_blocking_detected ? 0.96 : 1.0;
    if (diag.jpeg_blocking_detected) {
      params.depixel_strength = Math.round(clamp((diag.jpeg_blocking_score - 1.15) * 110, 35, 75));
      explanations.push(`JPEG 8×8 blocking (${diag.jpeg_blocking_score.toFixed(2)}): tempered sharpening + anti-aliasing (${params.depixel_strength}).`);
    } else if (highDistortion && diag.noise_sigma <= 7.0) {
      params.depixel_strength = 25;
      explanations.push(`Compression/distortion (PIQE ${diag.piqe_score.toFixed(0)}): softened sharpening & light artifact smoothing.`);
    } else {
      params.depixel_strength = 0;
    }
  } else {
    params.depixel_strength = 0;
    if (diag.fish_sharpness >= 8.5) {
      baseSharpen = 0.92;
      basePyramidDetail = 1.04;
      explanations.push(`Already crisp detail (FISH ${diag.fish_sharpness.toFixed(1)}): kept sharpening light to avoid halos.`);
    } else if (diag.noise_sigma < 2.5) {
      baseSharpen = diag.fish_sharpness < 5.0 ? 1.24 : 1.14;
      basePyramidDetail = diag.fish_sharpness < 5.0 ? 1.24 : 1.15;
    } else if (diag.fish_sharpness < 5.0 && diag.noise_sigma < 5.0) {
      baseSharpen = 1.16;
      basePyramidDetail = 1.18;
      explanations.push(`Fine detail softness (FISH ${diag.fish_sharpness.toFixed(1)}): lifted micro-texture & RCAS clarity.`);
    }
  }

  if (diag.blur_score > 0.45 && diag.noise_sigma < 8.5) {
    const noiseDamp = diag.noise_sigma > 4.5 ? 0.55 : 1.0;
    params.deblur_strength = Math.round(clamp((diag.blur_score - 0.4) * 95 * noiseDamp, 12, 48));
    params.sharpen_strength = Math.min(1.5, Math.round((baseSharpen + 0.22 * noiseDamp) * 100) / 100);
    params.pyramid_micro_texture = Math.min(1.4, Math.round((basePyramidDetail + 0.16 * noiseDamp) * 100) / 100);
    params.pyramid_structure_boost = 1.16;
    explanations.push(`Optical softness (blur ${diag.blur_score.toFixed(2)}): enabled shock deblur (${params.deblur_strength}) & extra detail.`);
  } else {
    params.deblur_strength = 0;
    params.sharpen_strength = baseSharpen;
    params.pyramid_micro_texture = basePyramidDetail;
    params.pyramid_structure_boost = 1.08;
  }

  // Distinguish flat underexposure from intentional dark-key studio/artistic frames
  const isTrueLowLight =
    diag.mean_luminance < 55.0 &&
    diag.shadow_clipping > 8.0 &&
    (diag.entropy < 6.4 || diag.backlight_detected);
  const isBacklitDark =
    diag.backlight_detected &&
    diag.shadow_clipping > 6.0 &&
    diag.mean_luminance < 95.0;
  const isDarkKey = diag.mean_luminance < 55.0 && !isTrueLowLight;

  if (isDarkKey) {
    params.enable_contrast = true;
    params.contrast_boost = 1.45;
    params.enable_zero_dce = false;
    params.brightness_shift = 0;
    explanations.push(`Dark-key scene (lum ${diag.mean_luminance.toFixed(0)}, entropy ${diag.entropy.toFixed(1)}): preserving moody shadows without lifting.`);
  } else if (diag.dynamic_range < 170 || diag.entropy < 6.5) {
    params.enable_contrast = true;
    params.contrast_boost = 2.05;
  } else if (diag.shadow_clipping > 5.0) {
    params.enable_contrast = true;
    params.contrast_boost = 1.9;
  } else {
    params.enable_contrast = true;
    params.contrast_boost = 1.55;
  }

  if (isTrueLowLight) {
    params.enable_zero_dce = true;
    params.zero_dce_strength = 0.65;
    params.brightness_shift = Math.round(clamp((65.0 - diag.mean_luminance) * 0.18, 2, 8));
    explanations.push(`Underexposed scene (lum ${diag.mean_luminance.toFixed(0)}): queued Zero-DCE lift (0.65).`);
  } else if (isBacklitDark) {
    params.enable_zero_dce = true;
    params.zero_dce_strength = 0.45;
    params.brightness_shift = 2;
    explanations.push(`Backlit shadows (${diag.shadow_clipping.toFixed(1)}%): added gentle Zero-DCE lift (0.45).`);
  } else if (!isDarkKey && diag.mean_luminance < 75.0) {
    params.enable_zero_dce = false;
    params.brightness_shift = Math.round(clamp((75.0 - diag.mean_luminance) * 0.24, 2, 11));
    explanations.push(`Dim exposure (lum ${diag.mean_luminance.toFixed(0)}): mild brightness lift (+${params.brightness_shift}).`);
  } else if (diag.mean_luminance > 185.0 || diag.highlight_clipping > 6.0) {
    params.enable_zero_dce = false;
    params.brightness_shift = Math.round(-clamp(2 + Math.max(0, diag.highlight_clipping - 3) * 0.5 + Math.max(0, diag.mean_luminance - 185) * 0.08, 2, 10));
    explanations.push(`Bright/clipped highlights (${diag.highlight_clipping.toFixed(1)}%): pulled exposure (${params.brightness_shift}).`);
  } else if (!isDarkKey) {
    params.enable_zero_dce = false;
    params.brightness_shift = 0;
  }

  if (diag.haze_detected && !isDarkKey) {
    params.enable_dehaze = true;
    params.dehaze_method = skyShare > 0.10 || diag.haze_index < 0.32 ? 'cap' : 'dcp';
    params.dehaze_strength = Math.round(clamp((diag.haze_index - 0.15) * 1.65, 0.28, 0.78) * 100) / 100;
    explanations.push(`Atmospheric haze (${diag.haze_index.toFixed(2)}): ${params.dehaze_method.toUpperCase()} dehaze (${params.dehaze_strength.toFixed(2)}).`);
  } else {
    params.enable_dehaze = false;
    params.dehaze_strength = 0.0;
  }

  if (diag.backlight_detected) {
    params.enable_local_tone = true;
    params.pyramid_method = 'fast_llf';
    params.pyramid_dynamic_range = 0.15;
    params.local_tone_strength = 0.62;
    params.shadow_boost = Math.round(clamp(0.5 + (diag.backlight_ratio - 1.6) * 0.2, 0.55, 0.85) * 100) / 100;
    params.highlight_recovery = Math.round(clamp(diag.highlight_clipping * 0.12, 0.35, 0.85) * 100) / 100;
    params.tone_transform = 'agx';
    params.agx_punch = 1.05;
    explanations.push(`Backlit subject (${diag.backlight_ratio.toFixed(1)}×): Fast LLF + AgX local tone mapping.`);
  } else if (!isDarkKey && (diag.shadow_clipping > 3.0 || diag.highlight_clipping > 2.0)) {
    params.enable_local_tone = true;
    params.pyramid_method = 'fast_llf';
    params.pyramid_dynamic_range = 0.1;
    params.local_tone_strength = Math.round(clamp(0.35 + (diag.shadow_clipping + diag.highlight_clipping) * 0.03, 0.3, 0.78) * 100) / 100;
    params.highlight_recovery = Math.round(clamp(diag.highlight_clipping * 0.12, 0.2, 0.9) * 100) / 100;
    params.shadow_boost = Math.round(clamp(diag.shadow_clipping * 0.1 + (shadowShare > 0.35 ? 0.1 : 0), 0.2, 0.8) * 100) / 100;
    if (diag.highlight_clipping > 3.0) {
      params.tone_transform = 'agx';
      params.agx_punch = 1.0;
      explanations.push(`Clipped highlights (${diag.highlight_clipping.toFixed(1)}%): AgX rolloff + Fast LLF recovery.`);
    } else {
      explanations.push(`Dynamic clipping detected: Fast LLF shadow/highlight recovery.`);
    }
  } else {
    params.enable_local_tone = false;
    params.pyramid_method = 'band';
    params.tone_transform = 'standard';
  }

  // Semantic subject tuning (skin, sky, foliage)
  if (skinShare >= 0.08) {
    params.color_space = 'okhsl';
    params.portrait_smooth = Math.round(clamp(28 + diag.noise_sigma * 2.2, 28, 46));
    params.eye_clarity = 1.35;
    params.vibrance_boost = 1.06;
    explanations.push(`Portrait skin (${Math.round(skinShare * 100)}%): Okhsl color + gentle skin smoothing (${params.portrait_smooth}).`);
  } else if (skyShare >= 0.16) {
    params.color_space = 'jzazbz';
    params.portrait_smooth = 0;
    params.eye_clarity = 1.0;
    params.vibrance_boost = 1.12;
    explanations.push(`Sky scene (${Math.round(skyShare * 100)}%): JzAzBz rendition with crisp vibrancy.`);
  } else if (foliageShare >= 0.18) {
    params.color_space = 'oklab';
    params.portrait_smooth = 0;
    params.eye_clarity = 1.0;
    params.vibrance_boost = 1.1;
    params.pyramid_micro_texture = Math.min(1.4, Math.round(((params.pyramid_micro_texture ?? 1.1) + 0.08) * 100) / 100);
    explanations.push(`Foliage scene (${Math.round(foliageShare * 100)}%): boosted micro-texture with controlled greens.`);
  } else {
    params.color_space = 'oklab';
    params.portrait_smooth = 0;
    params.eye_clarity = 1.0;
    params.vibrance_boost = 1.08;
  }

  params.color_temperature = Math.round(clamp(diag.color_cast_kelvin, -25, 25));
  params.color_tint = Math.round(clamp(diag.color_tint_offset, -25, 25));

  if (params.color_temperature !== 0 || params.color_tint !== 0) {
    explanations.push(`Color cast (${diag.color_cast_name}): CAT16 shift (${params.color_temperature}K / ${params.color_tint}T).`);
  }

  diag.explanations = explanations;
  return params;
}

/**
 * PIQE (Perception-based Image Quality Evaluator, Venkatanath et al., NCC 2015).
 * Divides the luminance plane into non-overlapping 16x16 blocks, identifies
 * spatially active blocks, estimates local distortion/blocking variance, and
 * returns a no-reference score in [0..100] (lower = better quality).
 */
export function estimatePIQE(grayIn: GrayBuffer): [number, string] {
  const gray = cropForEstimation(grayIn, 768);
  const { w, h, data } = gray;
  const B = 16;
  const bxCount = Math.floor(w / B);
  const byCount = Math.floor(h / B);
  if (bxCount < 2 || byCount < 2) return [0, 'Excellent'];

  // Mean-subtracted contrast-normalized (MSCN) approximation
  const blur = gaussianBlurGray(data, w, h, 7, 1.167);
  const n = w * h;
  const diffSq = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const d = data[i] - blur[i];
    diffSq[i] = d * d;
  }
  const varMap = gaussianBlurGray(diffSq, w, h, 7, 1.167);
  const mscn = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const sigma = Math.sqrt(Math.max(0, varMap[i]));
    mscn[i] = (data[i] - blur[i]) / (sigma + 1.0);
  }

  let activeBlocks = 0;
  let distortedSum = 0;
  const T_ACT = 0.08;
  const T_NOISE = 0.55;

  for (let by = 0; by < byCount; by++) {
    for (let bx = 0; bx < bxCount; bx++) {
      const y0 = by * B;
      const x0 = bx * B;
      let sum = 0;
      let sq = 0;
      for (let dy = 0; dy < B; dy++) {
        const row = (y0 + dy) * w + x0;
        for (let dx = 0; dx < B; dx++) {
          const v = mscn[row + dx];
          sum += v;
          sq += v * v;
        }
      }
      const mean = sum / (B * B);
      const bStd = Math.sqrt(Math.max(0, sq / (B * B) - mean * mean));
      if (bStd > T_ACT) {
        activeBlocks++;
        // Measure block-interior activity vs 1px boundary energy for blocking/blur/noise distortion
        let edgeDiff = 0;
        let innerDiff = 0;
        let eCnt = 0;
        let iCnt = 0;
        for (let dy = 0; dy < B; dy++) {
          const r = (y0 + dy) * w + x0;
          for (let dx = 1; dx < B; dx++) {
            const ad = Math.abs(mscn[r + dx] - mscn[r + dx - 1]);
            if (dx === 1 || dx === B - 1) {
              edgeDiff += ad;
              eCnt++;
            } else {
              innerDiff += ad;
              iCnt++;
            }
          }
        }
        const eMean = eCnt > 0 ? edgeDiff / eCnt : 0;
        const iMean = iCnt > 0 ? innerDiff / iCnt : 1e-4;
        const blockRatio = eMean / (iMean + 1e-4);

        // Combine abnormal blockiness + excess high-frequency variance
        const blkPenalty = clamp((blockRatio - 1.08) * 1.4, 0, 1);
        const stdPenalty = bStd > T_NOISE ? clamp((bStd - T_NOISE) / 0.85, 0, 1) : 0;
        const flatBlurPenalty = bStd < 0.22 ? clamp((0.22 - bStd) / 0.14, 0, 1) : 0;
        distortedSum += clamp(Math.max(blkPenalty, stdPenalty * 0.85, flatBlurPenalty * 0.75), 0, 1);
      }
    }
  }

  const totalBlocks = bxCount * byCount;
  const score =
    activeBlocks > 0
      ? clamp((distortedSum / activeBlocks) * 100.0 + (1.0 - activeBlocks / totalBlocks) * 8.0, 0, 100)
      : 50;
  const rounded = Math.round(score * 10) / 10;
  const cat = rounded < 22 ? 'Excellent' : rounded < 40 ? 'Good' : rounded < 60 ? 'Fair' : 'Poor';
  return [rounded, cat];
}

/**
 * Multi-Scale Wavelet Sharpness Index (FISH, Vu & Chandler, IEEE TIP 2012).
 * Computes log-energy across 3 levels of 2D Haar DWT detail subbands (LH, HL, HH)
 * with octave weights emphasizing fine high-frequency edge retention.
 */
export function estimateWaveletSharpnessFISH(grayIn: GrayBuffer): [number, string] {
  const gray = cropForEstimation(grayIn, 512);
  let curW = gray.w;
  let curH = gray.h;
  if (curW < 16 || curH < 16) return [0, 'Soft'];

  let cur = gray.data;
  const levelWeights = [4.0, 2.0, 1.0];
  let fish = 0;

  for (let lvl = 0; lvl < 3; lvl++) {
    const hw = curW >> 1;
    const hhDim = curH >> 1;
    if (hw < 4 || hhDim < 4) break;

    const ll = new Float32Array(hw * hhDim);
    let eLH = 0;
    let eHL = 0;
    let eHH = 0;
    const m = hw * hhDim;

    for (let y = 0; y < hhDim; y++) {
      const r0 = y * 2 * curW;
      const r1 = (y * 2 + 1) * curW;
      const dRow = y * hw;
      for (let x = 0; x < hw; x++) {
        const c = x * 2;
        const a = cur[r0 + c];
        const b = cur[r0 + c + 1];
        const cc = cur[r1 + c];
        const d = cur[r1 + c + 1];
        ll[dRow + x] = 0.5 * (a + b + cc + d);
        const lh = 0.5 * (a + b - cc - d);
        const hl = 0.5 * (a - b + cc - d);
        const hh = 0.5 * (a - b - cc + d);
        eLH += lh * lh;
        eHL += hl * hl;
        eHH += hh * hh;
      }
    }

    const sLH = Math.log10(1.0 + eLH / m);
    const sHL = Math.log10(1.0 + eHL / m);
    const sHH = Math.log10(1.0 + eHH / m);
    // Paper alpha=0.8 weight on HH diagonal band vs (LH+HL)/2
    const sLvl = 0.5 * (sLH + sHL) * 0.2 + sHH * 0.8;
    fish += levelWeights[lvl] * sLvl;

    cur = ll;
    curW = hw;
    curH = hhDim;
  }

  const rounded = Math.round(fish * 100) / 100;
  const cat = rounded >= 9.0 ? 'Sharp' : rounded >= 5.5 ? 'Balanced' : rounded >= 3.0 ? 'Soft' : 'Blurred';
  return [rounded, cat];
}

export function diagnoseImage(
  rgb: RGBBuffer,
  semanticBreakdown: Partial<SemanticBreakdown> = {}
): DiagnosticsResult {
  const gray = rgbToGray(rgb);
  const [noiseSigma, noiseCat] = estimateWaveletNoiseMAD(gray);
  const [chromaSigma, chromaCat] = estimateChromaWaveletNoiseMAD(rgb);
  const [blurScore, blurCat] = estimateOpticalBlur(gray, noiseSigma);
  const [entropy, dynRange, shadowClip, highClip, meanLum] = estimateDynamicRangeEntropy(gray);
  const [backlightRatio, isBacklit] = estimateSpatialLightingGeometry(gray);
  const [tempOffset, tintOffset, castName] = estimateShadesOfGrayIlluminant(rgb);
  const [hazeIndex, isHazy] = estimateAtmosphericHaze(rgb);
  const [blockingScore, isBlocked] = estimateJpegBlocking(gray);
  const [piqeScore, piqeCat] = estimatePIQE(gray);
  const [fishSharpness, fishCat] = estimateWaveletSharpnessFISH(gray);
  const styleCue = classifyContentStyleWithCues(rgb);

  const result: DiagnosticsResult = {
    noise_sigma: noiseSigma,
    noise_category: noiseCat,
    chroma_noise_sigma: chromaSigma,
    chroma_noise_category: chromaCat,
    blur_score: blurScore,
    blur_category: blurCat,
    entropy,
    dynamic_range: dynRange,
    shadow_clipping: shadowClip,
    highlight_clipping: highClip,
    mean_luminance: meanLum,
    backlight_ratio: backlightRatio,
    backlight_detected: isBacklit,
    color_cast_kelvin: tempOffset,
    color_tint_offset: tintOffset,
    color_cast_name: castName,
    haze_index: hazeIndex,
    haze_detected: isHazy,
    jpeg_blocking_score: blockingScore,
    jpeg_blocking_detected: isBlocked,
    piqe_score: piqeScore,
    piqe_category: piqeCat,
    fish_sharpness: fishSharpness,
    fish_category: fishCat,
    edge_to_texture: styleCue.edgeToTexture,
    gradient_smoothness: styleCue.gradientSmoothness,
    suggested_style: styleCue.style,
    style_confidence: styleCue.confidence,
    semantic_breakdown: semanticBreakdown,
    recommended_parameters: {},
    explanations: [],
  };

  result.recommended_parameters = autoTuneParameters(result);
  return result;
}
