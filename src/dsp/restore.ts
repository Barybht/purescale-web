import {
  clamp,
  cloneRGB,
  dilateRGB3x3,
  erodeRGB3x3,
  gaussianBlurGray,
  RGBBuffer,
  rgbToGray,
  sobelGray,
} from './utils';

function sampleBilinearRGB(src: RGBBuffer, x: number, y: number, c: number): number {
  const { w, h, data } = src;
  const cx = clamp(x, 0, w - 1);
  const cy = clamp(y, 0, h - 1);
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const x1 = Math.min(x0 + 1, w - 1);
  const y1 = Math.min(y0 + 1, h - 1);
  const fx = cx - x0;
  const fy = cy - y0;
  const v00 = data[(y0 * w + x0) * 3 + c];
  const v01 = data[(y0 * w + x1) * 3 + c];
  const v10 = data[(y1 * w + x0) * 3 + c];
  const v11 = data[(y1 * w + x1) * 3 + c];
  const v0 = v00 + (v01 - v00) * fx;
  const v1 = v10 + (v11 - v10) * fx;
  return v0 + (v1 - v0) * fy;
}

export function directionalSubpixelDepixelate(img: RGBBuffer, strength = 40): RGBBuffer {
  if (strength <= 0) return cloneRGB(img);
  const { w, h, data } = img;
  const alpha = (strength / 100.0) * 0.85;
  const gray = rgbToGray(img);
  const { gx, gy } = sobelGray(gray.data, w, h);
  const out = new Float32Array(w * h * 3);

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const gxv = gx[i];
      const gyv = gy[i];
      const mag = Math.sqrt(gxv * gxv + gyv * gyv);
      const gate = clamp((mag - 10.0) / 26.0, 0, 1);
      const wt = alpha * gate;
      const d = i * 3;
      if (wt <= 1e-4) {
        out[d] = data[d];
        out[d + 1] = data[d + 1];
        out[d + 2] = data[d + 2];
        continue;
      }
      const theta = 0.5 * Math.atan2(2.0 * gxv * gyv, gxv * gxv - gyv * gyv + 1e-5);
      const phi = theta + Math.PI * 0.5;
      const dx = Math.cos(phi);
      const dy = Math.sin(phi);
      for (let c = 0; c < 3; c++) {
        const s1 = sampleBilinearRGB(img, x + dx, y + dy, c);
        const s2 = sampleBilinearRGB(img, x - dx, y - dy, c);
        const tb = 0.5 * (s1 + s2);
        out[d + c] = clamp(Math.round((1.0 - wt) * data[d + c] + wt * tb), 0, 255);
      }
    }
  }
  return { w, h, data: out };
}

export function tensorSteeredShockFilter(img: RGBBuffer, strength = 40, iterations = 2): RGBBuffer {
  if (strength <= 0) return cloneRGB(img);
  const { w, h } = img;
  const n = w * h;
  const alpha = (strength / 100.0) * 0.7;
  let cur = cloneRGB(img);
  const iters = Math.max(1, Math.min(iterations, strength > 60 ? 3 : 2));

  for (let it = 0; it < iters; it++) {
    const dil = dilateRGB3x3(cur);
    const ero = erodeRGB3x3(cur);
    const gray = rgbToGray(cur);
    const blur = gaussianBlurGray(gray.data, w, h, 3, 0.7);
    const { gx: ix, gy: iy } = sobelGray(blur, w, h);
    const { gx: ixx, gy: ixy } = sobelGray(ix, w, h);
    const { gy: iyy } = sobelGray(iy, w, h);

    const ix2 = new Float32Array(n);
    const iy2 = new Float32Array(n);
    const ixyP = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      ix2[i] = ix[i] * ix[i];
      iy2[i] = iy[i] * iy[i];
      ixyP[i] = ix[i] * iy[i];
    }

    const jxx = gaussianBlurGray(ix2, w, h, 3, 1.0);
    const jyy = gaussianBlurGray(iy2, w, h, 3, 1.0);
    const jxy = gaussianBlurGray(ixyP, w, h, 3, 1.0);

    const next = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      const gradNormSq = ix2[i] + iy2[i] + 1e-5;
      const iEtaEta = (ix2[i] * ixx[i] + 2.0 * ix[i] * iy[i] * ixy[i] + iy2[i] * iyy[i]) / gradNormSq;
      const tr = jxx[i] + jyy[i];
      const det = jxx[i] * jyy[i] - jxy[i] * jxy[i];
      const sqrtDisc = Math.sqrt(Math.max(0, tr * tr - 4.0 * det));
      const l1 = 0.5 * (tr + sqrtDisc);
      const l2 = 0.5 * (tr - sqrtDisc);
      const coherence = clamp((l1 - l2) / (l1 + l2 + 1e-4), 0, 1);
      const wt = alpha * coherence;
      const choice = iEtaEta < 0 ? dil.data : ero.data;
      const d = i * 3;
      for (let c = 0; c < 3; c++) {
        next[d + c] = clamp(Math.round((1.0 - wt) * cur.data[d + c] + wt * choice[d + c]), 0, 255);
      }
    }
    cur = { w, h, data: next };
  }
  return cur;
}
