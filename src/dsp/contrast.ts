import { clamp, cloneRGB, gaussianBlurGray, reflect101, RGBBuffer, rgbToRec709 } from './utils';

export function bimefExposureFusion(img: RGBBuffer, contrastBoost = 1.8): RGBBuffer {
  if (contrastBoost <= 1.0) return cloneRGB(img);
  const { w, h, data } = img;
  const n = w * h;
  const luma = rgbToRec709(img, 1.0 / 255.0).data;

  // Keep kernel size fast while matching proportional blur radius
  const kSize = Math.min(35, Math.max(15, Math.floor(Math.min(w, h) * 0.03) | 1));
  const base = gaussianBlurGray(luma, w, h, kSize);
  const p = 1.0 + (contrastBoost - 1.0) * 0.25;
  const out = new Float32Array(n * 3);

  for (let i = 0; i < n; i++) {
    const lv = luma[i];
    const b = clamp(base[i], 0, 1);
    const detail = lv - b;
    const bp = Math.pow(b, p);
    const ombp = Math.pow(1.0 - b, p);
    const baseCurved = bp / (bp + ombp + 1e-6);

    const shadowGate = clamp((lv - 0.04) / 0.16, 0, 1);
    const highGate = clamp((0.96 - lv) / 0.16, 0, 1);
    const detailWeight = shadowGate * highGate;
    const detailBoosted = detail * (1.0 + (contrastBoost - 1.0) * 0.4 * detailWeight);
    const newLuma = clamp(baseCurved + detailBoosted, 0, 1);

    const ratio = lv > 1e-4 ? clamp(newLuma / (lv + 1e-4), 0.75, 1.45) : 1.0;
    const d = i * 3;
    out[d] = clamp(data[d] * ratio, 0, 255);
    out[d + 1] = clamp(data[d + 1] * ratio, 0, 255);
    out[d + 2] = clamp(data[d + 2] * ratio, 0, 255);
  }
  return { w, h, data: out };
}

export function contrastAdaptiveSharpen(img: RGBBuffer, strength = 1.2): RGBBuffer {
  if (strength <= 0.0) return cloneRGB(img);
  const { w, h, data } = img;
  const out = new Float32Array(w * h * 3);
  const interpDenom = 8.0 + (clamp(strength, 0, 3) / 3.0) * (3.5 - 8.0);
  const peak = -1.0 / (Math.max(interpDenom, 5.0) + 1e-5);

  for (let y = 0; y < h; y++) {
    const ym = reflect101(y - 1, h) * w;
    const y0 = y * w;
    const yp = reflect101(y + 1, h) * w;
    for (let x = 0; x < w; x++) {
      const xm = reflect101(x - 1, w);
      const xp = reflect101(x + 1, w);
      const idx = (y0 + x) * 3;
      const ib = (ym + x) * 3;
      const id = (y0 + xm) * 3;
      const iff = (y0 + xp) * 3;
      const ih = (yp + x) * 3;
      for (let c = 0; c < 3; c++) {
        const e = data[idx + c];
        const b = data[ib + c];
        const d = data[id + c];
        const f = data[iff + c];
        const hh = data[ih + c];
        const mn = Math.min(e, b, d, f, hh);
        const mx = Math.max(e, b, d, f, hh);
        const amp = clamp(Math.min(mn, 255.0 - mx) / (mx + 1e-5), 0, 1);
        const wt = amp * peak;
        const val = (e + wt * (b + d + f + hh)) / (1.0 + 4.0 * wt);
        out[idx + c] = clamp(val, 0, 255);
      }
    }
  }
  return { w, h, data: out };
}

/**
 * AMD FidelityFX Robust Contrast-Adaptive Sharpening (RCAS).
 * Computes peak-limited lobe weights from the 5-tap cross neighborhood
 * with local noise-floor attenuation (FSR_RCAS_DENOISE) to avoid amplifying
 * grain or flat gradients.
 */
export function rcasSharpen(
  img: RGBBuffer,
  strength = 1.2,
  noiseSigma: number | null = null
): RGBBuffer {
  if (strength <= 0.0) return cloneRGB(img);
  const { w, h, data } = img;
  const out = new Float32Array(w * h * 3);

  // FidelityFX RCAS max negative lobe limit (0.25 - 1/16 = 0.1875)
  const RCAS_LIMIT = 0.1875;
  const sharp = clamp(strength / 2.2, 0.0, 1.35);
  const inv255 = 1.0 / 255.0;
  // Optional extra noise-floor sensitivity scaled by measured sigma
  const noiseGate = noiseSigma !== null ? clamp(noiseSigma / 14.0, 0.0, 0.85) : 0.18;

  for (let y = 0; y < h; y++) {
    const ym = reflect101(y - 1, h) * w;
    const y0 = y * w;
    const yp = reflect101(y + 1, h) * w;
    for (let x = 0; x < w; x++) {
      const xm = reflect101(x - 1, w);
      const xp = reflect101(x + 1, w);

      const iE = (y0 + x) * 3;
      const iB = (ym + x) * 3;
      const iD = (y0 + xm) * 3;
      const iF = (y0 + xp) * 3;
      const iH = (yp + x) * 3;

      const eR = data[iE] * inv255;
      const eG = data[iE + 1] * inv255;
      const eB = data[iE + 2] * inv255;
      const bR = data[iB] * inv255;
      const bG = data[iB + 1] * inv255;
      const bB = data[iB + 2] * inv255;
      const dR = data[iD] * inv255;
      const dG = data[iD + 1] * inv255;
      const dB = data[iD + 2] * inv255;
      const fR = data[iF] * inv255;
      const fG = data[iF + 1] * inv255;
      const fB = data[iF + 2] * inv255;
      const hR = data[iH] * inv255;
      const hG = data[iH + 1] * inv255;
      const hB = data[iH + 2] * inv255;

      // Fast approximate luma matching FidelityFX RCAS (0.5*G + 0.25*(R+B))
      const eL = 0.5 * eG + 0.25 * (eR + eB);
      const bL = 0.5 * bG + 0.25 * (bR + bB);
      const dL = 0.5 * dG + 0.25 * (dR + dB);
      const fL = 0.5 * fG + 0.25 * (fR + fB);
      const hL = 0.5 * hG + 0.25 * (hR + hB);

      // Local contrast range & noise-floor estimate (FSR_RCAS_DENOISE)
      const mn4L = Math.min(bL, dL, fL, hL);
      const mx4L = Math.max(bL, dL, fL, hL);
      const rangeL = Math.max(1e-5, Math.max(mx4L, eL) - Math.min(mn4L, eL));
      const nzRaw = 0.25 * (bL + dL + fL + hL) - eL;
      const nz = clamp(Math.abs(nzRaw) / rangeL, 0.0, 1.0);
      const noiseAtten = 1.0 - noiseGate * nz;

      // Per-channel min/max peak limiting across the 4 outer taps
      const mnR = Math.min(bR, dR, fR, hR);
      const mnG = Math.min(bG, dG, fG, hG);
      const mnB = Math.min(bB, dB, fB, hB);
      const mxR = Math.max(bR, dR, fR, hR);
      const mxG = Math.max(bG, dG, fG, hG);
      const mxB = Math.max(bB, dB, fB, hB);

      // Limiters include center pixel for extra halo immunity
      const mn4R = Math.min(mnR, eR);
      const mn4G = Math.min(mnG, eG);
      const mn4B = Math.min(mnB, eB);
      const mx4R = Math.max(mxR, eR);
      const mx4G = Math.max(mxG, eG);
      const mx4B = Math.max(mxB, eB);

      const hitMinR = mn4R / (4.0 * Math.max(mxR, 1e-5));
      const hitMinG = mn4G / (4.0 * Math.max(mxG, 1e-5));
      const hitMinB = mn4B / (4.0 * Math.max(mxB, 1e-5));

      const hitMaxR = (1.0 - mx4R) / (4.0 * mnR - 4.0 - 1e-5);
      const hitMaxG = (1.0 - mx4G) / (4.0 * mnG - 4.0 - 1e-5);
      const hitMaxB = (1.0 - mx4B) / (4.0 * mnB - 4.0 - 1e-5);

      const lobeR = Math.max(-hitMinR, hitMaxR);
      const lobeG = Math.max(-hitMinG, hitMaxG);
      const lobeB = Math.max(-hitMinB, hitMaxB);

      let lobe = Math.max(-RCAS_LIMIT, Math.min(Math.max(lobeR, lobeG, lobeB), 0.0)) * sharp * noiseAtten;
      // Extra gentle attenuation on completely flat areas below noise floor
      if (rangeL < (noiseSigma ? (noiseSigma * 1.4) * inv255 : 0.012)) {
        lobe *= clamp(rangeL / Math.max(1e-4, noiseSigma ? (noiseSigma * 1.4) * inv255 : 0.012), 0, 1);
      }

      const rcpL = 1.0 / (4.0 * lobe + 1.0);
      out[iE] = clamp((lobe * (bR + dR + fR + hR) + eR) * rcpL * 255.0, 0, 255);
      out[iE + 1] = clamp((lobe * (bG + dG + fG + hG) + eG) * rcpL * 255.0, 0, 255);
      out[iE + 2] = clamp((lobe * (bB + dB + fB + hB) + eB) * rcpL * 255.0, 0, 255);
    }
  }
  return { w, h, data: out };
}
