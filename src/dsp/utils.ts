export interface RGBBuffer {
  w: number;
  h: number;
  /** Length w * h * 3, RGB order, values in [0, 255] float32 */
  data: Float32Array;
}

export interface GrayBuffer {
  w: number;
  h: number;
  data: Float32Array;
}

export function clamp(v: number, lo: number, hi: number): number {
  return v >= lo ? (v <= hi ? v : hi) : lo;
}

export function reflect101(idx: number, len: number): number {
  if (len <= 1 || !Number.isFinite(idx)) return 0;
  let i = Math.trunc(idx);
  while (i < 0 || i >= len) {
    if (i < 0) i = -i;
    if (i >= len) i = 2 * len - 2 - i;
  }
  return i;
}

export function imageDataToRGB(img: ImageData): { rgb: RGBBuffer; alpha: Uint8ClampedArray; isGrayscale: boolean } {
  const { width: w, height: h, data: src } = img;
  const n = w * h;
  const data = new Float32Array(n * 3);
  const alpha = new Uint8ClampedArray(n);
  let isGrayscale = true;
  for (let i = 0; i < n; i++) {
    const s = i * 4;
    const d = i * 3;
    const r = src[s];
    const g = src[s + 1];
    const b = src[s + 2];
    data[d] = r;
    data[d + 1] = g;
    data[d + 2] = b;
    alpha[i] = src[s + 3];
    if (isGrayscale && (r !== g || g !== b)) {
      isGrayscale = false;
    }
  }
  return { rgb: { w, h, data }, alpha, isGrayscale };
}

export function rgbToImageData(rgb: RGBBuffer, alpha?: Uint8ClampedArray, isGrayscale = false): ImageData {
  const { w, h, data } = rgb;
  const n = w * h;
  const out = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const d = i * 4;
    if (isGrayscale) {
      const y = clamp(Math.round(0.299 * data[s] + 0.587 * data[s + 1] + 0.114 * data[s + 2]), 0, 255);
      out[d] = y;
      out[d + 1] = y;
      out[d + 2] = y;
    } else {
      out[d] = clamp(Math.round(data[s]), 0, 255);
      out[d + 1] = clamp(Math.round(data[s + 1]), 0, 255);
      out[d + 2] = clamp(Math.round(data[s + 2]), 0, 255);
    }
    out[d + 3] = alpha ? alpha[i] : 255;
  }
  return new ImageData(out, w, h);
}

export function rgbToGray(rgb: RGBBuffer): GrayBuffer {
  const { w, h, data } = rgb;
  const n = w * h;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    out[i] = 0.299 * data[s] + 0.587 * data[s + 1] + 0.114 * data[s + 2];
  }
  return { w, h, data: out };
}

export function rgbToRec709(rgb: RGBBuffer, scale = 1.0): GrayBuffer {
  const { w, h, data } = rgb;
  const n = w * h;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    out[i] = (0.2126 * data[s] + 0.7152 * data[s + 1] + 0.0722 * data[s + 2]) * scale;
  }
  return { w, h, data: out };
}

export function cloneRGB(src: RGBBuffer): RGBBuffer {
  return { w: src.w, h: src.h, data: new Float32Array(src.data) };
}

export function cloneGray(src: GrayBuffer): GrayBuffer {
  return { w: src.w, h: src.h, data: new Float32Array(src.data) };
}

/** OpenCV-compatible BGR2YCrCb (0..255) returned as separate Y, Cr, Cb Float32Arrays */
export function rgbToYCrCb(rgb: RGBBuffer): { y: Float32Array; cr: Float32Array; cb: Float32Array } {
  const n = rgb.w * rgb.h;
  const y = new Float32Array(n);
  const cr = new Float32Array(n);
  const cb = new Float32Array(n);
  const d = rgb.data;
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const r = d[s];
    const g = d[s + 1];
    const b = d[s + 2];
    const yv = 0.299 * r + 0.587 * g + 0.114 * b;
    y[i] = yv;
    cr[i] = clamp((r - yv) * 0.713 + 128.0, 0, 255);
    cb[i] = clamp((b - yv) * 0.564 + 128.0, 0, 255);
  }
  return { y, cr, cb };
}

export function yCrCbToRGB(y: Float32Array, cr: Float32Array, cb: Float32Array, w: number, h: number): RGBBuffer {
  const n = w * h;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const yv = y[i];
    const crd = cr[i] - 128.0;
    const cbd = cb[i] - 128.0;
    const d = i * 3;
    out[d] = clamp(yv + 1.403 * crd, 0, 255);
    out[d + 1] = clamp(yv - 0.714 * crd - 0.344 * cbd, 0, 255);
    out[d + 2] = clamp(yv + 1.773 * cbd, 0, 255);
  }
  return { w, h, data: out };
}

/** OpenCV-compatible RGB2HSV (H in 0..180, S in 0..255, V in 0..255) */
export function rgbToHsvSatMean(rgb: RGBBuffer): number {
  const n = rgb.w * rgb.h;
  const d = rgb.data;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const s = i * 3;
    const r = d[s];
    const g = d[s + 1];
    const b = d[s + 2];
    const mx = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const mn = r < g ? (r < b ? r : b) : (g < b ? g : b);
    if (mx > 0) sum += (mx - mn) / mx;
  }
  return n > 0 ? sum / n : 0;
}

export function resizeGrayLinear(src: GrayBuffer, targetW: number, targetH: number): GrayBuffer {
  const { w, h, data } = src;
  if (w === targetW && h === targetH) return cloneGray(src);
  const out = new Float32Array(targetW * targetH);
  const scaleX = w / targetW;
  const scaleY = h / targetH;
  for (let y = 0; y < targetH; y++) {
    const sy = clamp((y + 0.5) * scaleY - 0.5, 0, h - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(y0 + 1, h - 1);
    const fy = sy - y0;
    const row0 = y0 * w;
    const row1 = y1 * w;
    const outRow = y * targetW;
    for (let x = 0; x < targetW; x++) {
      const sx = clamp((x + 0.5) * scaleX - 0.5, 0, w - 1);
      const x0 = Math.floor(sx);
      const x1 = Math.min(x0 + 1, w - 1);
      const fx = sx - x0;
      const v0 = data[row0 + x0] + (data[row0 + x1] - data[row0 + x0]) * fx;
      const v1 = data[row1 + x0] + (data[row1 + x1] - data[row1 + x0]) * fx;
      out[outRow + x] = v0 + (v1 - v0) * fy;
    }
  }
  return { w: targetW, h: targetH, data: out };
}

export function resizeRGBLinear(src: RGBBuffer, targetW: number, targetH: number): RGBBuffer {
  const { w, h, data } = src;
  if (w === targetW && h === targetH) return cloneRGB(src);
  const out = new Float32Array(targetW * targetH * 3);
  const scaleX = w / targetW;
  const scaleY = h / targetH;
  for (let y = 0; y < targetH; y++) {
    const sy = clamp((y + 0.5) * scaleY - 0.5, 0, h - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(y0 + 1, h - 1);
    const fy = sy - y0;
    const outRow = y * targetW * 3;
    for (let x = 0; x < targetW; x++) {
      const sx = clamp((x + 0.5) * scaleX - 0.5, 0, w - 1);
      const x0 = Math.floor(sx);
      const x1 = Math.min(x0 + 1, w - 1);
      const fx = sx - x0;
      const i00 = (y0 * w + x0) * 3;
      const i01 = (y0 * w + x1) * 3;
      const i10 = (y1 * w + x0) * 3;
      const i11 = (y1 * w + x1) * 3;
      const o = outRow + x * 3;
      for (let c = 0; c < 3; c++) {
        const v0 = data[i00 + c] + (data[i01 + c] - data[i00 + c]) * fx;
        const v1 = data[i10 + c] + (data[i11 + c] - data[i10 + c]) * fx;
        out[o + c] = v0 + (v1 - v0) * fy;
      }
    }
  }
  return { w: targetW, h: targetH, data: out };
}

export function resizeRGB(src: RGBBuffer, targetW: number, targetH: number): RGBBuffer {
  const { w, h, data } = src;
  if (w === targetW && h === targetH) return cloneRGB(src);
  // Area averaging for downscaling
  if (targetW < w && targetH < h) {
    const out = new Float32Array(targetW * targetH * 3);
    const scaleX = w / targetW;
    const scaleY = h / targetH;
    for (let y = 0; y < targetH; y++) {
      const sy0 = Math.floor(y * scaleY);
      const sy1 = Math.min(h, Math.ceil((y + 1) * scaleY));
      for (let x = 0; x < targetW; x++) {
        const sx0 = Math.floor(x * scaleX);
        const sx1 = Math.min(w, Math.ceil((x + 1) * scaleX));
        let sr = 0, sg = 0, sb = 0, cnt = 0;
        for (let sy = sy0; sy < sy1; sy++) {
          let idx = (sy * w + sx0) * 3;
          for (let sx = sx0; sx < sx1; sx++) {
            sr += data[idx];
            sg += data[idx + 1];
            sb += data[idx + 2];
            idx += 3;
            cnt++;
          }
        }
        const inv = cnt > 0 ? 1 / cnt : 1;
        const o = (y * targetW + x) * 3;
        out[o] = sr * inv;
        out[o + 1] = sg * inv;
        out[o + 2] = sb * inv;
      }
    }
    return { w: targetW, h: targetH, data: out };
  }
  return resizeRGBLinear(src, targetW, targetH);
}

export function resizeGrayArea(src: GrayBuffer, targetW: number, targetH: number): GrayBuffer {
  const { w, h, data } = src;
  if (w === targetW && h === targetH) return cloneGray(src);
  if (targetW >= w || targetH >= h) return resizeGrayLinear(src, targetW, targetH);
  const out = new Float32Array(targetW * targetH);
  const scaleX = w / targetW;
  const scaleY = h / targetH;
  for (let y = 0; y < targetH; y++) {
    const sy0 = Math.floor(y * scaleY);
    const sy1 = Math.min(h, Math.ceil((y + 1) * scaleY));
    for (let x = 0; x < targetW; x++) {
      const sx0 = Math.floor(x * scaleX);
      const sx1 = Math.min(w, Math.ceil((x + 1) * scaleX));
      let sum = 0, cnt = 0;
      for (let sy = sy0; sy < sy1; sy++) {
        const row = sy * w;
        for (let sx = sx0; sx < sx1; sx++) {
          sum += data[row + sx];
          cnt++;
        }
      }
      out[y * targetW + x] = cnt > 0 ? sum / cnt : 0;
    }
  }
  return { w: targetW, h: targetH, data: out };
}

function sinc(x: number): number {
  if (Math.abs(x) < 1e-6) return 1.0;
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

function lanczos4Weight(x: number): number {
  const ax = Math.abs(x);
  if (ax >= 4.0) return 0.0;
  return sinc(ax) * sinc(ax * 0.25);
}

/** Separable Lanczos-4 sinc interpolation for RGB images */
export function resizeRGBLanczos4(src: RGBBuffer, targetW: number, targetH: number): RGBBuffer {
  const { w, h, data } = src;
  if (w === targetW && h === targetH) return cloneRGB(src);

  const a = 4;
  // Horizontal pass
  const tmp = new Float32Array(targetW * h * 3);
  const scaleX = w / targetW;
  const filterScaleX = Math.max(1.0, scaleX);
  const supportX = a * filterScaleX;

  const hIndices: Int32Array[] = new Array(targetW);
  const hWeights: Float32Array[] = new Array(targetW);
  for (let x = 0; x < targetW; x++) {
    const center = (x + 0.5) * scaleX - 0.5;
    const start = Math.floor(center - supportX) + 1;
    const end = Math.ceil(center + supportX) - 1;
    const len = end - start + 1;
    const idxs = new Int32Array(len);
    const wts = new Float32Array(len);
    let sum = 0;
    for (let k = 0; k < len; k++) {
      const sx = start + k;
      idxs[k] = reflect101(sx, w);
      const wt = lanczos4Weight((sx - center) / filterScaleX);
      wts[k] = wt;
      sum += wt;
    }
    const inv = Math.abs(sum) > 1e-6 ? 1 / sum : 1;
    for (let k = 0; k < len; k++) wts[k] *= inv;
    hIndices[x] = idxs;
    hWeights[x] = wts;
  }

  for (let y = 0; y < h; y++) {
    const srcRow = y * w;
    const tmpRow = y * targetW;
    for (let x = 0; x < targetW; x++) {
      const idxs = hIndices[x];
      const wts = hWeights[x];
      let r = 0, g = 0, b = 0;
      for (let k = 0; k < idxs.length; k++) {
        const s = (srcRow + idxs[k]) * 3;
        const wt = wts[k];
        r += data[s] * wt;
        g += data[s + 1] * wt;
        b += data[s + 2] * wt;
      }
      const d = (tmpRow + x) * 3;
      tmp[d] = r;
      tmp[d + 1] = g;
      tmp[d + 2] = b;
    }
  }

  // Vertical pass
  const out = new Float32Array(targetW * targetH * 3);
  const scaleY = h / targetH;
  const filterScaleY = Math.max(1.0, scaleY);
  const supportY = a * filterScaleY;

  const maxLen = Math.ceil(supportY * 2) + 2;
  const idxs = new Int32Array(maxLen);
  const wts = new Float32Array(maxLen);
  for (let y = 0; y < targetH; y++) {
    const center = (y + 0.5) * scaleY - 0.5;
    const start = Math.floor(center - supportY) + 1;
    const end = Math.ceil(center + supportY) - 1;
    const len = end - start + 1;
    let sum = 0;
    for (let k = 0; k < len; k++) {
      const sy = start + k;
      idxs[k] = reflect101(sy, h);
      const wt = lanczos4Weight((sy - center) / filterScaleY);
      wts[k] = wt;
      sum += wt;
    }
    const inv = Math.abs(sum) > 1e-6 ? 1 / sum : 1;
    for (let k = 0; k < len; k++) wts[k] *= inv;

    const outRow = y * targetW * 3;
    for (let x = 0; x < targetW; x++) {
      let r = 0, g = 0, b = 0;
      const col = x * 3;
      for (let k = 0; k < len; k++) {
        const s = idxs[k] * targetW * 3 + col;
        const wt = wts[k];
        r += tmp[s] * wt;
        g += tmp[s + 1] * wt;
        b += tmp[s + 2] * wt;
      }
      const d = outRow + col;
      out[d] = clamp(r, 0, 255);
      out[d + 1] = clamp(g, 0, 255);
      out[d + 2] = clamp(b, 0, 255);
    }
  }
  return { w: targetW, h: targetH, data: out };
}

export function resizeAlphaLanczos4(alpha: Uint8ClampedArray, w: number, h: number, targetW: number, targetH: number): Uint8ClampedArray {
  if (w === targetW && h === targetH) return new Uint8ClampedArray(alpha);
  const f = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) f[i] = alpha[i];
  const resized = resizeGrayLinear({ w, h, data: f }, targetW, targetH);
  const out = new Uint8ClampedArray(targetW * targetH);
  for (let i = 0; i < targetW * targetH; i++) out[i] = clamp(Math.round(resized.data[i]), 0, 255);
  return out;
}

/** O(N) separable box filter on a single-channel Float32Array with reflect padding */
export function boxFilterGray(src: Float32Array, w: number, h: number, rx: number, ry = rx): Float32Array {
  if (rx <= 0 && ry <= 0) return new Float32Array(src);
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  const kw = 2 * rx + 1;
  const invW = 1 / kw;
  const fastXEnd = w - rx;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    for (let dx = -rx; dx <= rx; dx++) {
      sum += src[row + reflect101(dx, w)];
    }
    tmp[row] = sum * invW;
    if (rx + 1 < fastXEnd) {
      let x = 1;
      for (; x <= rx; x++) {
        sum += src[row + reflect101(x + rx, w)] - src[row + reflect101(x - rx - 1, w)];
        tmp[row + x] = sum * invW;
      }
      for (; x < fastXEnd; x++) {
        sum += src[row + x + rx] - src[row + x - rx - 1];
        tmp[row + x] = sum * invW;
      }
      for (; x < w; x++) {
        sum += src[row + reflect101(x + rx, w)] - src[row + reflect101(x - rx - 1, w)];
        tmp[row + x] = sum * invW;
      }
    } else {
      for (let x = 1; x < w; x++) {
        sum += src[row + reflect101(x + rx, w)] - src[row + reflect101(x - rx - 1, w)];
        tmp[row + x] = sum * invW;
      }
    }
  }

  const kh = 2 * ry + 1;
  const invH = 1 / kh;
  const fastYEnd = h - ry;
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let dy = -ry; dy <= ry; dy++) {
      sum += tmp[reflect101(dy, h) * w + x];
    }
    out[x] = sum * invH;
    if (ry + 1 < fastYEnd) {
      let y = 1;
      for (; y <= ry; y++) {
        sum += tmp[reflect101(y + ry, h) * w + x] - tmp[reflect101(y - ry - 1, h) * w + x];
        out[y * w + x] = sum * invH;
      }
      for (; y < fastYEnd; y++) {
        sum += tmp[(y + ry) * w + x] - tmp[(y - ry - 1) * w + x];
        out[y * w + x] = sum * invH;
      }
      for (; y < h; y++) {
        sum += tmp[reflect101(y + ry, h) * w + x] - tmp[reflect101(y - ry - 1, h) * w + x];
        out[y * w + x] = sum * invH;
      }
    } else {
      for (let y = 1; y < h; y++) {
        sum += tmp[reflect101(y + ry, h) * w + x] - tmp[reflect101(y - ry - 1, h) * w + x];
        out[y * w + x] = sum * invH;
      }
    }
  }
  return out;
}

/** O(N) separable Gaussian blur on a single-channel Float32Array */
export function gaussianBlurGray(src: Float32Array, w: number, h: number, ksize: number, sigma?: number): Float32Array {
  const k = Math.max(3, ksize | 1);
  const r = (k - 1) >> 1;
  const sig = sigma && sigma > 0 ? sigma : 0.3 * ((k - 1) * 0.5 - 1) + 0.8;
  const kernel = new Float32Array(k);
  let ksum = 0;
  for (let i = -r; i <= r; i++) {
    const v = Math.exp(-(i * i) / (2 * sig * sig));
    kernel[i + r] = v;
    ksum += v;
  }
  for (let i = 0; i < k; i++) kernel[i] /= ksum;

  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  const xMidEnd = w - r;
  const hasInteriorX = r < xMidEnd;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    if (hasInteriorX) {
      for (let x = 0; x < r; x++) {
        let s = 0;
        for (let i = -r; i <= r; i++) s += src[row + reflect101(x + i, w)] * kernel[i + r];
        tmp[row + x] = s;
      }
      for (let x = r; x < xMidEnd; x++) {
        let s = 0;
        const base = row + x - r;
        for (let i = 0; i < k; i++) s += src[base + i] * kernel[i];
        tmp[row + x] = s;
      }
      for (let x = xMidEnd; x < w; x++) {
        let s = 0;
        for (let i = -r; i <= r; i++) s += src[row + reflect101(x + i, w)] * kernel[i + r];
        tmp[row + x] = s;
      }
    } else {
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let i = -r; i <= r; i++) s += src[row + reflect101(x + i, w)] * kernel[i + r];
        tmp[row + x] = s;
      }
    }
  }

  const yMidEnd = h - r;
  const hasInteriorY = r < yMidEnd;
  const yOffs = new Int32Array(k);
  for (let y = 0; y < h; y++) {
    const outRow = y * w;
    if (hasInteriorY && y >= r && y < yMidEnd) {
      const yStart = (y - r) * w;
      for (let x = 0; x < w; x++) {
        let s = 0;
        let idx = yStart + x;
        for (let i = 0; i < k; i++) {
          s += tmp[idx] * kernel[i];
          idx += w;
        }
        out[outRow + x] = s;
      }
    } else {
      for (let i = -r; i <= r; i++) yOffs[i + r] = reflect101(y + i, h) * w;
      for (let x = 0; x < w; x++) {
        let s = 0;
        for (let i = 0; i < k; i++) s += tmp[yOffs[i] + x] * kernel[i];
        out[outRow + x] = s;
      }
    }
  }
  return out;
}

/** Separable Gaussian blur on RGBBuffer */
export function gaussianBlurRGB(src: RGBBuffer, ksize: number, sigma?: number): RGBBuffer {
  const { w, h, data } = src;
  const k = Math.max(3, ksize | 1);
  const r = (k - 1) >> 1;
  const sig = sigma && sigma > 0 ? sigma : 0.3 * ((k - 1) * 0.5 - 1) + 0.8;
  const kernel = new Float32Array(k);
  let ksum = 0;
  for (let i = -r; i <= r; i++) {
    const v = Math.exp(-(i * i) / (2 * sig * sig));
    kernel[i + r] = v;
    ksum += v;
  }
  for (let i = 0; i < k; i++) kernel[i] /= ksum;

  const tmp = new Float32Array(w * h * 3);
  const out = new Float32Array(w * h * 3);
  const xMidEnd = w - r;
  const hasInteriorX = r < xMidEnd;

  for (let y = 0; y < h; y++) {
    const row = y * w;
    if (hasInteriorX) {
      for (let x = 0; x < r; x++) {
        let sr = 0, sg = 0, sb = 0;
        for (let i = -r; i <= r; i++) {
          const s = (row + reflect101(x + i, w)) * 3;
          const wt = kernel[i + r];
          sr += data[s] * wt;
          sg += data[s + 1] * wt;
          sb += data[s + 2] * wt;
        }
        const d = (row + x) * 3;
        tmp[d] = sr;
        tmp[d + 1] = sg;
        tmp[d + 2] = sb;
      }
      for (let x = r; x < xMidEnd; x++) {
        let sr = 0, sg = 0, sb = 0;
        let s = (row + x - r) * 3;
        for (let i = 0; i < k; i++) {
          const wt = kernel[i];
          sr += data[s] * wt;
          sg += data[s + 1] * wt;
          sb += data[s + 2] * wt;
          s += 3;
        }
        const d = (row + x) * 3;
        tmp[d] = sr;
        tmp[d + 1] = sg;
        tmp[d + 2] = sb;
      }
      for (let x = xMidEnd; x < w; x++) {
        let sr = 0, sg = 0, sb = 0;
        for (let i = -r; i <= r; i++) {
          const s = (row + reflect101(x + i, w)) * 3;
          const wt = kernel[i + r];
          sr += data[s] * wt;
          sg += data[s + 1] * wt;
          sb += data[s + 2] * wt;
        }
        const d = (row + x) * 3;
        tmp[d] = sr;
        tmp[d + 1] = sg;
        tmp[d + 2] = sb;
      }
    } else {
      for (let x = 0; x < w; x++) {
        let sr = 0, sg = 0, sb = 0;
        for (let i = -r; i <= r; i++) {
          const s = (row + reflect101(x + i, w)) * 3;
          const wt = kernel[i + r];
          sr += data[s] * wt;
          sg += data[s + 1] * wt;
          sb += data[s + 2] * wt;
        }
        const d = (row + x) * 3;
        tmp[d] = sr;
        tmp[d + 1] = sg;
        tmp[d + 2] = sb;
      }
    }
  }

  const yMidEnd = h - r;
  const hasInteriorY = r < yMidEnd;
  const rowStride3 = w * 3;
  const yOffs = new Int32Array(k);
  for (let y = 0; y < h; y++) {
    const outRow = y * w;
    if (hasInteriorY && y >= r && y < yMidEnd) {
      const yStart = (y - r) * rowStride3;
      for (let x = 0; x < w; x++) {
        let sr = 0, sg = 0, sb = 0;
        let s = yStart + x * 3;
        for (let i = 0; i < k; i++) {
          const wt = kernel[i];
          sr += tmp[s] * wt;
          sg += tmp[s + 1] * wt;
          sb += tmp[s + 2] * wt;
          s += rowStride3;
        }
        const d = (outRow + x) * 3;
        out[d] = sr;
        out[d + 1] = sg;
        out[d + 2] = sb;
      }
    } else {
      for (let i = -r; i <= r; i++) yOffs[i + r] = reflect101(y + i, h) * rowStride3;
      for (let x = 0; x < w; x++) {
        let sr = 0, sg = 0, sb = 0;
        const col3 = x * 3;
        for (let i = 0; i < k; i++) {
          const s = yOffs[i] + col3;
          const wt = kernel[i];
          sr += tmp[s] * wt;
          sg += tmp[s + 1] * wt;
          sb += tmp[s + 2] * wt;
        }
        const d = (outRow + x) * 3;
        out[d] = sr;
        out[d + 1] = sg;
        out[d + 2] = sb;
      }
    }
  }
  return { w, h, data: out };
}

/** Separable 2D morphological erosion (min filter) on single-channel Float32Array */
export function erodeGray(src: Float32Array, w: number, h: number, radius: number): Float32Array {
  const tmp = new Float32Array(w * h);
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let mn = Infinity;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(w - 1, x + radius);
      for (let xx = x0; xx <= x1; xx++) {
        const v = src[row + xx];
        if (v < mn) mn = v;
      }
      tmp[row + x] = mn;
    }
  }
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(h - 1, y + radius);
    const outRow = y * w;
    for (let x = 0; x < w; x++) {
      let mn = Infinity;
      for (let yy = y0; yy <= y1; yy++) {
        const v = tmp[yy * w + x];
        if (v < mn) mn = v;
      }
      out[outRow + x] = mn;
    }
  }
  return out;
}

export function erodeRGB3x3(src: RGBBuffer): RGBBuffer {
  const { w, h, data } = src;
  const out = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - 1);
    const y1 = Math.min(h - 1, y + 1);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - 1);
      const x1 = Math.min(w - 1, x + 1);
      let mr = Infinity, mg = Infinity, mb = Infinity;
      for (let yy = y0; yy <= y1; yy++) {
        for (let xx = x0; xx <= x1; xx++) {
          const s = (yy * w + xx) * 3;
          if (data[s] < mr) mr = data[s];
          if (data[s + 1] < mg) mg = data[s + 1];
          if (data[s + 2] < mb) mb = data[s + 2];
        }
      }
      const d = (y * w + x) * 3;
      out[d] = mr;
      out[d + 1] = mg;
      out[d + 2] = mb;
    }
  }
  return { w, h, data: out };
}

export function dilateRGB3x3(src: RGBBuffer): RGBBuffer {
  const { w, h, data } = src;
  const out = new Float32Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const y0 = Math.max(0, y - 1);
    const y1 = Math.min(h - 1, y + 1);
    for (let x = 0; x < w; x++) {
      const x0 = Math.max(0, x - 1);
      const x1 = Math.min(w - 1, x + 1);
      let mr = -Infinity, mg = -Infinity, mb = -Infinity;
      for (let yy = y0; yy <= y1; yy++) {
        for (let xx = x0; xx <= x1; xx++) {
          const s = (yy * w + xx) * 3;
          if (data[s] > mr) mr = data[s];
          if (data[s + 1] > mg) mg = data[s + 1];
          if (data[s + 2] > mb) mb = data[s + 2];
        }
      }
      const d = (y * w + x) * 3;
      out[d] = mr;
      out[d + 1] = mg;
      out[d + 2] = mb;
    }
  }
  return { w, h, data: out };
}

/** 3x3 Sobel X and Y derivatives with reflect101 borders */
export function sobelGray(src: Float32Array, w: number, h: number): { gx: Float32Array; gy: Float32Array } {
  const gx = new Float32Array(w * h);
  const gy = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const ym = reflect101(y - 1, h) * w;
    const y0 = y * w;
    const yp = reflect101(y + 1, h) * w;
    for (let x = 0; x < w; x++) {
      const xm = reflect101(x - 1, w);
      const xp = reflect101(x + 1, w);
      const a = src[ym + xm], b = src[ym + x], c = src[ym + xp];
      const d = src[y0 + xm],                  f = src[y0 + xp];
      const g = src[yp + xm], hh = src[yp + x], ii = src[yp + xp];
      gx[y0 + x] = (c - a) + 2 * (f - d) + (ii - g);
      gy[y0 + x] = (g - a) + 2 * (hh - b) + (ii - c);
    }
  }
  return { gx, gy };
}

/** Compute median of a Float32Array using uniform strided subsampling on large arrays */
export function median(arr: Float32Array): number {
  const n = arr.length;
  if (n === 0) return 0;
  let copy: Float32Array;
  if (n > 32768) {
    const stride = Math.max(1, Math.floor(n / 32768));
    const sampleLen = Math.ceil(n / stride);
    copy = new Float32Array(sampleLen);
    let k = 0;
    for (let i = 0; i < n; i += stride) copy[k++] = arr[i];
    copy = copy.subarray(0, k);
  } else {
    copy = new Float32Array(arr);
  }
  copy.sort();
  const len = copy.length;
  const mid = len >> 1;
  return len & 1 ? copy[mid] : 0.5 * (copy[mid - 1] + copy[mid]);
}

export function yieldToUI(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}
