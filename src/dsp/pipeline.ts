import {
  applyStyleProfile,
  AUTO_STYLE_CONFIDENCE,
  DiagnosticsResult,
  PhotoSrModel,
  PipelineConfig,
  ProcessingMode,
  ProcessingResult,
  SemanticBreakdown,
} from '../types/purescale';
import { bradfordCat16WhiteBalance, jzazbzVibrance, okhslVibrance, oklabVibrance } from './color';
import { bimefExposureFusion, contrastAdaptiveSharpen, rcasSharpen } from './contrast';
import { atmosphericDehaze, capDehaze } from './dehaze';
import { diagnoseImage } from './diagnostics';
import { bayesShrinkWaveletDenoise, sideWindowFilter, sideWindowGuidedFilter } from './filters';
import { portraitSkinSmoothDSP } from './portrait';
import { fastLocalLaplacianFilter, multiscaleLaplacianFilter } from './pyramid';
import { directionalSubpixelDepixelate, tensorSteeredShockFilter } from './restore';
import { computeSpatialGuidanceMaps, extractSemanticMasks, SemanticMasks } from './semantic';
import { agxToneTransform, localToneMapping } from './tone';
import { edgeAdaptiveUpsample } from './upsample';
import { runNeuralSuperRes, runZeroDCELowLight } from '../neural/engine';
import { getModelStatus, ModelKey } from '../neural/models';
import { detectFacesYuNet, enhanceEyeClarity } from '../neural/portrait';
import {
  clamp,
  imageDataToRGB,
  resizeAlphaLanczos4,
  resizeGrayLinear,
  RGBBuffer,
  rgbToGray,
  rgbToImageData,
  yieldToUI,
} from './utils';

export class PipelineCancelledError extends Error {
  constructor(stage: string) {
    super(`Cancelled before stage: ${stage}`);
    this.name = 'PipelineCancelledError';
  }
}

export interface RunPipelineOptions {
  progress?: (stage: string, ratio: number) => void;
  shouldCancel?: () => boolean;
  explicitFields?: Set<keyof PipelineConfig>;
  precomputed?: {
    rgb?: RGBBuffer;
    alpha?: Uint8ClampedArray;
    isGrayscale?: boolean;
    diag?: DiagnosticsResult;
    semMasks?: SemanticMasks;
  };
}

function blendWithDenoiseMap(cur: RGBBuffer, denoised: RGBBuffer, denoiseMap: Float32Array | null): RGBBuffer {
  if (!denoiseMap) return denoised;
  const n = cur.w * cur.h;
  const out = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const a = clamp(denoiseMap[i] / 1.5, 0.2, 1.0);
    const d = i * 3;
    out[d] = clamp(Math.round(a * denoised.data[d] + (1.0 - a) * cur.data[d]), 0, 255);
    out[d + 1] = clamp(Math.round(a * denoised.data[d + 1] + (1.0 - a) * cur.data[d + 1]), 0, 255);
    out[d + 2] = clamp(Math.round(a * denoised.data[d + 2] + (1.0 - a) * cur.data[d + 2]), 0, 255);
  }
  return { w: cur.w, h: cur.h, data: out };
}

function scaledDetailMap(
  detailMap: Float32Array | null,
  srcW: number,
  srcH: number,
  curW: number,
  curH: number
): Float32Array | null {
  if (!detailMap) return null;
  if (srcW === curW && srcH === curH) return detailMap;
  return resizeGrayLinear({ w: srcW, h: srcH, data: detailMap }, curW, curH).data;
}

function applyVibrance(img: RGBBuffer, cfg: PipelineConfig): RGBBuffer {
  if (cfg.color_space === 'okhsl') return okhslVibrance(img, cfg.vibrance_boost);
  if (cfg.color_space === 'jzazbz') return jzazbzVibrance(img, cfg.vibrance_boost);
  return oklabVibrance(img, cfg.vibrance_boost);
}

function applyDenoise(
  img: RGBBuffer,
  cfg: PipelineConfig,
  noiseSigma: number | null,
  chromaSigma: number | null,
  radiusScale: number,
  maxIters: number
): RGBBuffer {
  if (cfg.denoise_method === 'bayes') {
    return bayesShrinkWaveletDenoise(img, cfg.denoise_intensity, noiseSigma, chromaSigma);
  }
  const r = Math.max(1, Math.round(cfg.denoise_intensity / radiusScale));
  if (cfg.denoise_method === 'swgf') {
    return sideWindowGuidedFilter(img, r, maxIters, noiseSigma);
  }
  return sideWindowFilter(img, r, maxIters, noiseSigma);
}

function applyPyramid(
  img: RGBBuffer,
  cfg: PipelineConfig,
  noiseDamping: number,
  drComp: number,
  sDetailMap: Float32Array | null
): RGBBuffer {
  if (cfg.pyramid_method === 'fast_llf') {
    return fastLocalLaplacianFilter(img, cfg.pyramid_micro_texture, cfg.pyramid_structure_boost, noiseDamping, drComp, sDetailMap);
  }
  return multiscaleLaplacianFilter(img, cfg.pyramid_micro_texture, cfg.pyramid_structure_boost, noiseDamping, drComp, sDetailMap);
}

function applySharpen(img: RGBBuffer, cfg: PipelineConfig, strength: number, noiseSigma: number | null): RGBBuffer {
  if (cfg.sharpen_method === 'rcas') {
    return rcasSharpen(img, strength, noiseSigma);
  }
  return contrastAdaptiveSharpen(img, strength);
}

export async function runPureScalePipeline(
  sourceImageData: ImageData,
  inputConfig: PipelineConfig,
  opts: RunPipelineOptions = {}
): Promise<ProcessingResult> {
  const tStart = performance.now();
  const stageLatencies: Record<string, number> = {};
  let cfg: PipelineConfig = { ...inputConfig };
  const progress = opts.progress ?? (() => {});
  const shouldCancel = opts.shouldCancel ?? (() => false);

  const report = async (stage: string, ratio: number) => {
    if (ratio < 1.0 && shouldCancel()) {
      throw new PipelineCancelledError(stage);
    }
    progress(stage, ratio);
    await yieldToUI();
  };

  const decoded = opts.precomputed?.rgb
    ? {
        rgb: opts.precomputed.rgb,
        alpha: opts.precomputed.alpha,
        isGrayscale: opts.precomputed.isGrayscale ?? false,
      }
    : imageDataToRGB(sourceImageData);
  let cur: RGBBuffer = decoded.rgb;
  let alpha: Uint8ClampedArray | undefined = decoded.alpha;
  const isGrayscale = decoded.isGrayscale;
  const origW = cur.w;
  const origH = cur.h;
  const destW = Math.max(1, Math.round(origW * cfg.scale));
  const destH = Math.max(1, Math.round(origH * cfg.scale));

  if (cfg.enable_memory_guard) {
    const maxPixels = Math.floor(cfg.max_megapixels * 1_000_000);
    if (origW * origH > maxPixels) {
      throw new Error(
        `Input resolution (${origW}x${origH} = ${((origW * origH) / 1e6).toFixed(2)} MP) exceeds safety threshold (${cfg.max_megapixels.toFixed(1)} MP).`
      );
    }
    if (destW * destH > maxPixels) {
      throw new Error(
        `Target resolution (${destW}x${destH} = ${((destW * destH) / 1e6).toFixed(2)} MP at ${cfg.scale}x) exceeds safety threshold (${cfg.max_megapixels.toFixed(1)} MP). Reduce scale or raise Memory Guard.`
      );
    }
  }

  let neuralFallbackUsed = false;
  let activeBackend = 'Browser CPU (PureDSP)';
  let facesDetected = 0;

  // STAGE -1: AUTONOMOUS DIAGNOSTICS & AUTO-TUNING
  let diagResult: DiagnosticsResult | null = null;
  let semMasks: SemanticMasks | null = null;
  let detailMap: Float32Array | null = null;
  let denoiseMap: Float32Array | null = null;
  let semanticBreakdown: Partial<SemanticBreakdown> = {};

  if (cfg.enable_diagnostics || cfg.auto_tune || cfg.auto_style) {
    await report('Autonomous Signal Diagnostics', 0.04);
    const t0 = performance.now();
    // Compute semantics up front when auto-tuning so skin/sky coverage steers parameters accurately
    if (cfg.auto_tune || (cfg.enable_semantic_guidance && cfg.mode !== ProcessingMode.NEURAL_AI)) {
      semMasks = opts.precomputed?.semMasks ?? extractSemanticMasks(cur);
      semanticBreakdown = semMasks.breakdown;
    }
    diagResult = opts.precomputed?.diag ?? diagnoseImage(cur, semanticBreakdown);
    stageLatencies.diagnostics = performance.now() - t0;

    if (cfg.auto_tune && diagResult.recommended_parameters) {
      cfg = { ...cfg, ...diagResult.recommended_parameters };
      if (cfg.enable_zero_dce) {
        const zd = await getModelStatus('zerodce');
        if (!zd.cached) cfg.enable_zero_dce = false;
      }
      if (cfg.eye_clarity > 1.01) {
        const yn = await getModelStatus('yunet');
        if (!yn.cached) cfg.eye_clarity = 1.0;
      }
    }
  }

  if (cfg.auto_style && diagResult && diagResult.style_confidence >= AUTO_STYLE_CONFIDENCE) {
    const suggested = diagResult.suggested_style;
    if (suggested === 'manga') {
      if (cfg.mode !== ProcessingMode.PURE_DSP) {
        const [m2x, m4x] = await Promise.all([getModelStatus('manga'), getModelStatus('manga4x')]);
        if (m2x.cached || m4x.cached) {
          cfg.sr_style = 'manga';
          if (cfg.manga_sr_model === 'mangajanai4x' && !m4x.cached && m2x.cached) {
            cfg.manga_sr_model = 'mangajanai2x';
          } else if (cfg.manga_sr_model === 'mangajanai2x' && !m2x.cached && m4x.cached) {
            cfg.manga_sr_model = 'mangajanai4x';
          }
        } else if (cfg.style_profile === null) {
          cfg.style_profile = 'manga';
        }
      } else if (cfg.style_profile === null) {
        cfg.style_profile = 'manga';
      }
    } else if (suggested === 'anime') {
      if (cfg.mode !== ProcessingMode.PURE_DSP) {
        const [a4x, a2x] = await Promise.all([getModelStatus('anime'), getModelStatus('animesharp2x')]);
        if (a4x.cached || a2x.cached) {
          cfg.sr_style = 'anime';
          if (cfg.anime_sr_model === 'animesharp2x' && !a2x.cached && a4x.cached) {
            cfg.anime_sr_model = 'animev3';
          } else if (cfg.anime_sr_model === 'animev3' && !a4x.cached && a2x.cached) {
            cfg.anime_sr_model = 'animesharp2x';
          }
        } else if (cfg.style_profile === null) {
          cfg.style_profile = 'anime';
        }
      } else if (cfg.style_profile === null) {
        cfg.style_profile = 'anime';
      }
    } else if (suggested === 'photo' && cfg.sr_style !== 'photo') {
      if (cfg.mode !== ProcessingMode.PURE_DSP) {
        const photoOrder: { key: ModelKey; model: PhotoSrModel }[] = [
          { key: 'photo', model: 'realesr' },
          { key: 'span', model: 'span' },
          { key: 'nomos4x', model: 'nomos4x' },
          { key: 'ultrasharp', model: 'ultrasharp' },
          { key: 'realplksr', model: 'realplksr' },
          { key: 'span2x', model: 'span2x' },
          { key: 'nomos2x', model: 'nomos2x' },
        ];
        const photoStatuses = await Promise.all(photoOrder.map((p) => getModelStatus(p.key)));
        const currentIdx = photoOrder.findIndex((p) => p.model === cfg.photo_sr_model);
        const firstCachedIdx = photoStatuses.findIndex((s) => s.cached);
        if (firstCachedIdx >= 0) {
          cfg.sr_style = 'photo';
          if (currentIdx < 0 || !photoStatuses[currentIdx]?.cached) {
            cfg.photo_sr_model = photoOrder[firstCachedIdx].model;
          }
        } else if (cfg.style_profile === null) {
          cfg.style_profile = 'photo';
        }
      } else if (cfg.style_profile === null) {
        cfg.style_profile = 'photo';
      }
    }
  }
  cfg = applyStyleProfile(cfg, opts.explicitFields);
  if (
    cfg.mode === ProcessingMode.PURE_DSP &&
    cfg.auto_style &&
    (cfg.style_profile === 'anime' || cfg.style_profile === 'manga')
  ) {
    const label = cfg.style_profile === 'manga' ? 'Manga' : 'Anime';
    activeBackend = `Browser CPU (PureDSP · ${label})`;
  }

  // STAGE -0.5: MULTI-CUE SEMANTIC REGION PARSING
  const needsDetail =
    cfg.enable_pyramid &&
    (Math.abs(cfg.pyramid_micro_texture - 1.0) >= 0.02 || Math.abs(cfg.pyramid_structure_boost - 1.0) >= 0.02);
  const needsDenoiseMap = cfg.enable_denoise && cfg.denoise_intensity > 0;
  const semanticConsumed = (needsDetail || needsDenoiseMap) && cfg.mode !== ProcessingMode.NEURAL_AI;

  if (cfg.enable_semantic_guidance && semanticConsumed) {
    await report('Multi-Cue Semantic Parsing', 0.08);
    const t0 = performance.now();
    if (!semMasks) {
      semMasks = extractSemanticMasks(cur);
      semanticBreakdown = semMasks.breakdown;
      if (diagResult) diagResult.semantic_breakdown = semanticBreakdown;
    }
    const g = rgbToGray(cur);
    const guide = new Float32Array(g.data.length);
    for (let i = 0; i < guide.length; i++) guide[i] = g.data[i] / 255.0;
    [detailMap, denoiseMap] = computeSpatialGuidanceMaps(semMasks, guide);
    stageLatencies.semantic_parsing = performance.now() - t0;
  }

  // STAGE 0: PRE-RESTORATION CONDITIONING
  if (cfg.depixel_strength > 0) {
    await report('Subpixel Anti-Aliasing', 0.12);
    const t0 = performance.now();
    cur = directionalSubpixelDepixelate(cur, cfg.depixel_strength);
    stageLatencies.pre_depixel = performance.now() - t0;
  }
  if (cfg.deblur_strength > 0) {
    await report('Structure Tensor Shock Deblur', 0.15);
    const t0 = performance.now();
    cur = tensorSteeredShockFilter(cur, cfg.deblur_strength);
    stageLatencies.pre_deblur = performance.now() - t0;
  }

  // STAGE 0.75: ZERO-DCE LOW-LIGHT CURVE ENHANCEMENT (OPTIONAL ONNX)
  if (cfg.enable_zero_dce && cfg.zero_dce_strength > 0.01) {
    try {
      await report('Zero-DCE Low-Light Enhancement', 0.18);
      const t0 = performance.now();
      const zd = await runZeroDCELowLight(cur, {
        strength: cfg.zero_dce_strength,
        onProgress: (stage, r) => progress(stage, 0.16 + r * 0.04),
        shouldCancel,
      });
      cur = zd.rgb;
      stageLatencies.zero_dce = performance.now() - t0;
    } catch (err) {
      if (shouldCancel() || (err instanceof Error && err.message === 'Cancelled')) {
        throw new PipelineCancelledError('Zero-DCE Low-Light Enhancement');
      }
      console.warn('Zero-DCE skipped:', err);
    }
  }

  // STAGE 1: ATMOSPHERIC DEHAZING (DCP / CAP)
  if (cfg.enable_dehaze && cfg.dehaze_strength > 0) {
    const label = cfg.dehaze_method === 'cap' ? 'Atmospheric Dehazing (CAP)' : 'Atmospheric Dehazing (DCP)';
    await report(label, 0.2);
    const t0 = performance.now();
    cur =
      cfg.dehaze_method === 'cap'
        ? capDehaze(cur, cfg.dehaze_strength)
        : atmosphericDehaze(cur, cfg.dehaze_strength);
    stageLatencies[cfg.dehaze_method === 'cap' ? 'cap_dehaze' : 'dcp_dehaze'] = performance.now() - t0;
  }

  const swfCleanSkip =
    diagResult !== null &&
    diagResult.noise_sigma < 2.0 &&
    diagResult.chroma_noise_sigma < 2.5 &&
    cfg.denoise_intensity <= 35;

  if (cfg.mode === ProcessingMode.PURE_DSP) {
    if (cfg.enable_denoise && cfg.denoise_intensity > 0 && !swfCleanSkip) {
      const denLabel =
        cfg.denoise_method === 'bayes'
          ? 'Wavelet Denoising (BayesShrink)'
          : cfg.denoise_method === 'swgf'
            ? 'Structural Denoising (SWGF)'
            : 'Structural Denoising (SWF)';
      await report(denLabel, 0.26);
      const t0 = performance.now();
      const iters = cfg.denoise_intensity <= 75 ? 1 : 2;
      const denoised = applyDenoise(
        cur,
        cfg,
        diagResult?.noise_sigma ?? null,
        diagResult?.chroma_noise_sigma ?? null,
        28.0,
        iters
      );
      cur = blendWithDenoiseMap(cur, denoised, denoiseMap);
      stageLatencies.swf_denoise = performance.now() - t0;
    }

    if (cfg.scale !== 1.0) {
      await report('Edge-Adaptive Spatial Upsampling (EASU)', 0.38);
      const t0 = performance.now();
      cur = edgeAdaptiveUpsample(cur, cfg.scale);
      if (alpha) alpha = resizeAlphaLanczos4(alpha, origW, origH, destW, destH);
      stageLatencies.easu_upsample = performance.now() - t0;
    }

    const sDetailMap = scaledDetailMap(detailMap, origW, origH, cur.w, cur.h);

    if (cfg.enable_pyramid) {
      await report(
        cfg.pyramid_method === 'fast_llf' ? 'Fast Local Laplacian Filter (Aubry)' : 'Multiscale Local Laplacian Pyramid',
        0.52
      );
      const t0 = performance.now();
      cur = applyPyramid(
        cur,
        cfg,
        diagResult && diagResult.noise_sigma > 4.0 ? 0.15 : 0.0,
        cfg.pyramid_dynamic_range,
        sDetailMap
      );
      stageLatencies.multiscale_laplacian = performance.now() - t0;
    }

    if (cfg.enable_contrast && cfg.contrast_boost > 1.0) {
      await report('Dynamic Range Fusion (BIMEF)', 0.64);
      const t0 = performance.now();
      cur = bimefExposureFusion(cur, cfg.contrast_boost);
      stageLatencies.bimef_contrast = performance.now() - t0;
    }

    if (
      cfg.enable_local_tone &&
      (cfg.local_tone_strength > 0.001 || cfg.highlight_recovery > 0.001 || cfg.shadow_boost > 0.001)
    ) {
      await report('Local Tone-Mapping & Highlight Reconstruction', 0.7);
      const t0 = performance.now();
      cur = localToneMapping(cur, cfg.local_tone_strength, cfg.highlight_recovery, cfg.shadow_boost);
      stageLatencies.local_tone = performance.now() - t0;
    }

    if (cfg.tone_transform === 'agx') {
      await report('AgX Display Transform', 0.72);
      const t0 = performance.now();
      cur = agxToneTransform(cur, 1.0, cfg.agx_punch);
      stageLatencies.agx_tone = performance.now() - t0;
    }

    if (cfg.brightness_shift !== 0) {
      await report('Exposure Offset', 0.74);
      const d = cur.data;
      for (let i = 0; i < d.length; i++) d[i] = clamp(d[i] + cfg.brightness_shift, 0, 255);
    }

    if (cfg.sharpen_strength > 0) {
      await report(
        cfg.sharpen_method === 'rcas' ? 'Robust Contrast-Adaptive Sharpening (RCAS)' : 'Contrast-Adaptive Sharpening (CAS)',
        0.8
      );
      const t0 = performance.now();
      cur = applySharpen(cur, cfg, cfg.sharpen_strength, diagResult?.noise_sigma ?? null);
      stageLatencies.cas_sharpen = performance.now() - t0;
    }

    if (cfg.portrait_smooth > 0 && semMasks) {
      await report('Portrait Skin Smoothing (FGF)', 0.85);
      const t0 = performance.now();
      const sSkin = resizeGrayLinear({ w: semMasks.w, h: semMasks.h, data: semMasks.skin }, cur.w, cur.h).data;
      const pRes = portraitSkinSmoothDSP(cur, sSkin, cfg.portrait_smooth);
      cur = pRes.rgb;
      facesDetected = pRes.facesDetected;
      stageLatencies.portrait_retouch = performance.now() - t0;
    }

    if (
      cfg.eye_clarity > 1.01 &&
      cfg.style_profile !== 'manga' &&
      cfg.sr_style !== 'anime' &&
      cfg.sr_style !== 'manga' &&
      cfg.portrait_smooth > 0
    ) {
      try {
        await report('Eye Catchlight Clarity (YuNet)', 0.88);
        const t0 = performance.now();
        const faces = await detectFacesYuNet(cur, {
          onProgress: (stage, r) => progress(stage, 0.85 + r * 0.04),
          shouldCancel,
        });
        if (faces.length > 0) {
          facesDetected = faces.length;
          cur = enhanceEyeClarity(cur, faces, cfg.eye_clarity);
        }
        stageLatencies.yunet_eye_clarity = performance.now() - t0;
      } catch (err) {
        if (shouldCancel() || (err instanceof Error && err.message === 'Cancelled')) {
          throw new PipelineCancelledError('Eye Catchlight Clarity (YuNet)');
        }
        console.warn('YuNet eye clarity skipped:', err);
      }
    }

    if (Math.abs(cfg.vibrance_boost - 1.0) >= 1e-3) {
      const vibLabel =
        cfg.color_space === 'okhsl'
          ? 'Perceptual Vibrance (Okhsl)'
          : cfg.color_space === 'jzazbz'
            ? 'Perceptual Vibrance (JzAzBz)'
            : 'Perceptual Vibrance (Oklab)';
      await report(vibLabel, 0.92);
      const t0 = performance.now();
      cur = applyVibrance(cur, cfg);
      stageLatencies.oklab_vibrance = performance.now() - t0;
    }

    if (cfg.color_temperature !== 0 || cfg.color_tint !== 0) {
      await report('White Balance (CAT16)', 0.96);
      const t0 = performance.now();
      cur = bradfordCat16WhiteBalance(cur, cfg.color_temperature, cfg.color_tint);
      stageLatencies.cat16_wb = performance.now() - t0;
    }
  } else if (cfg.mode === ProcessingMode.NEURAL_AI) {
    if (cfg.scale !== 1.0) {
      const t0 = performance.now();
      try {
        const sr = await runNeuralSuperRes(cur, {
          style: cfg.sr_style,
          photoModel: cfg.photo_sr_model,
          animeModel: cfg.anime_sr_model,
          mangaModel: cfg.manga_sr_model,
          targetScale: cfg.scale,
          enableFast2x: cfg.enable_fast_2x,
          onProgress: (stage, r) => progress(stage, 0.22 + r * 0.56),
          shouldCancel,
        });
        cur = sr.rgb;
        if (alpha) alpha = resizeAlphaLanczos4(alpha, origW, origH, destW, destH);
        activeBackend = `${sr.modelName} (${sr.provider.toUpperCase()})`;
        neuralFallbackUsed = false;
      } catch (err) {
        if (shouldCancel() || (err instanceof Error && err.message === 'Cancelled')) {
          throw new PipelineCancelledError('Neural AI Super-Resolution');
        }
        console.warn('Neural SR failed, falling back to EASU:', err);
        neuralFallbackUsed = true;
        activeBackend = `EASU DSP fallback (${err instanceof Error ? err.message : 'offline'})`;
        await report('Neural AI unavailable — EASU DSP fallback', 0.4);
        cur = edgeAdaptiveUpsample(cur, cfg.scale);
        if (alpha) alpha = resizeAlphaLanczos4(alpha, origW, origH, destW, destH);
      }
      stageLatencies.neural_superres = performance.now() - t0;
    } else {
      activeBackend = 'Browser Neural (1.0x pass-through)';
    }

    if (cfg.enable_pyramid) {
      await report(
        cfg.pyramid_method === 'fast_llf' ? 'Fast Local Laplacian Refinement' : 'Multiscale Laplacian Refinement',
        0.84
      );
      const t1 = performance.now();
      cur = applyPyramid(cur, cfg, 0, cfg.pyramid_dynamic_range, null);
      stageLatencies.multiscale_laplacian = performance.now() - t1;
    }
  } else {
    // Hybrid mode: pre-denoise + ONNX SR + full multiscale DSP
    if (cfg.enable_denoise && cfg.denoise_intensity > 0 && !swfCleanSkip) {
      await report(`Pre-Denoising (${cfg.denoise_method.toUpperCase()})`, 0.22);
      const t0 = performance.now();
      const denoised = applyDenoise(
        cur,
        cfg,
        diagResult?.noise_sigma ?? null,
        diagResult?.chroma_noise_sigma ?? null,
        40.0,
        1
      );
      cur = blendWithDenoiseMap(cur, denoised, denoiseMap);
      stageLatencies.swf_pre_denoise = performance.now() - t0;
    }

    if (cfg.scale !== 1.0) {
      const t0 = performance.now();
      try {
        const sr = await runNeuralSuperRes(cur, {
          style: cfg.sr_style,
          photoModel: cfg.photo_sr_model,
          animeModel: cfg.anime_sr_model,
          mangaModel: cfg.manga_sr_model,
          targetScale: cfg.scale,
          enableFast2x: cfg.enable_fast_2x,
          onProgress: (stage, r) => progress(stage, 0.26 + r * 0.3),
          shouldCancel,
        });
        cur = sr.rgb;
        if (alpha) alpha = resizeAlphaLanczos4(alpha, origW, origH, destW, destH);
        activeBackend = `Hybrid ${sr.modelName} (${sr.provider.toUpperCase()}) + PureDSP`;
        neuralFallbackUsed = false;
      } catch (err) {
        if (shouldCancel() || (err instanceof Error && err.message === 'Cancelled')) {
          throw new PipelineCancelledError('Hybrid Neural Super-Resolution');
        }
        console.warn('Hybrid Neural SR failed, falling back to EASU:', err);
        neuralFallbackUsed = true;
        activeBackend = `Hybrid EASU fallback + PureDSP`;
        await report('Neural SR unavailable — EASU DSP fallback', 0.42);
        cur = edgeAdaptiveUpsample(cur, cfg.scale);
        if (alpha) alpha = resizeAlphaLanczos4(alpha, origW, origH, destW, destH);
      }
      stageLatencies.neural_superres = performance.now() - t0;
    } else {
      activeBackend = 'Hybrid PureDSP (1.0x)';
    }

    const sDetailMap = scaledDetailMap(detailMap, origW, origH, cur.w, cur.h);

    if (cfg.enable_pyramid) {
      await report(
        cfg.pyramid_method === 'fast_llf' ? 'Fast Local Laplacian Filter (Aubry)' : 'Multiscale Local Laplacian Pyramid',
        0.62
      );
      const t1 = performance.now();
      cur = applyPyramid(
        cur,
        cfg,
        diagResult && diagResult.noise_sigma > 4.0 ? 0.1 : 0.0,
        cfg.pyramid_dynamic_range,
        sDetailMap
      );
      stageLatencies.multiscale_laplacian = performance.now() - t1;
    }

    if (cfg.enable_contrast && cfg.contrast_boost > 1.0) {
      await report('Dynamic Range Fusion (BIMEF)', 0.7);
      const t1 = performance.now();
      cur = bimefExposureFusion(cur, cfg.contrast_boost);
      stageLatencies.bimef_contrast = performance.now() - t1;
    }

    if (
      cfg.enable_local_tone &&
      (cfg.local_tone_strength > 0.001 || cfg.highlight_recovery > 0.001 || cfg.shadow_boost > 0.001)
    ) {
      await report('Local Tone-Mapping & Highlight Reconstruction', 0.75);
      const t1 = performance.now();
      cur = localToneMapping(cur, cfg.local_tone_strength, cfg.highlight_recovery, cfg.shadow_boost);
      stageLatencies.local_tone = performance.now() - t1;
    }

    if (cfg.tone_transform === 'agx') {
      await report('AgX Display Transform', 0.77);
      const t1 = performance.now();
      cur = agxToneTransform(cur, 1.0, cfg.agx_punch);
      stageLatencies.agx_tone = performance.now() - t1;
    }

    if (cfg.brightness_shift !== 0) {
      await report('Exposure Offset', 0.78);
      const d = cur.data;
      for (let i = 0; i < d.length; i++) d[i] = clamp(d[i] + cfg.brightness_shift, 0, 255);
    }

    if (cfg.sharpen_strength > 0) {
      await report(
        cfg.sharpen_method === 'rcas' ? 'Micro-Texture Sharpening (RCAS)' : 'Micro-Texture Sharpening (CAS)',
        0.82
      );
      const t1 = performance.now();
      cur = applySharpen(cur, cfg, cfg.sharpen_strength * 0.7, diagResult?.noise_sigma ?? null);
      stageLatencies.cas_sharpen = performance.now() - t1;
    }

    if (cfg.portrait_smooth > 0 && semMasks) {
      await report('Portrait Skin Smoothing (FGF)', 0.86);
      const t1 = performance.now();
      const sSkin = resizeGrayLinear({ w: semMasks.w, h: semMasks.h, data: semMasks.skin }, cur.w, cur.h).data;
      const pRes = portraitSkinSmoothDSP(cur, sSkin, cfg.portrait_smooth);
      cur = pRes.rgb;
      facesDetected = pRes.facesDetected;
      stageLatencies.portrait_retouch = performance.now() - t1;
    }

    if (
      cfg.eye_clarity > 1.01 &&
      cfg.style_profile !== 'manga' &&
      cfg.sr_style !== 'anime' &&
      cfg.sr_style !== 'manga' &&
      cfg.portrait_smooth > 0
    ) {
      try {
        await report('Eye Catchlight Clarity (YuNet)', 0.89);
        const t1 = performance.now();
        const faces = await detectFacesYuNet(cur, {
          onProgress: (stage, r) => progress(stage, 0.86 + r * 0.04),
          shouldCancel,
        });
        if (faces.length > 0) {
          facesDetected = faces.length;
          cur = enhanceEyeClarity(cur, faces, cfg.eye_clarity);
        }
        stageLatencies.yunet_eye_clarity = performance.now() - t1;
      } catch (err) {
        if (shouldCancel() || (err instanceof Error && err.message === 'Cancelled')) {
          throw new PipelineCancelledError('Eye Catchlight Clarity (YuNet)');
        }
        console.warn('YuNet eye clarity skipped:', err);
      }
    }

    if (Math.abs(cfg.vibrance_boost - 1.0) >= 1e-3) {
      const vibLabel =
        cfg.color_space === 'okhsl'
          ? 'Perceptual Vibrance (Okhsl)'
          : cfg.color_space === 'jzazbz'
            ? 'Perceptual Vibrance (JzAzBz)'
            : 'Perceptual Vibrance (Oklab)';
      await report(vibLabel, 0.93);
      const t1 = performance.now();
      cur = applyVibrance(cur, cfg);
      stageLatencies.oklab_vibrance = performance.now() - t1;
    }

    if (cfg.color_temperature !== 0 || cfg.color_tint !== 0) {
      await report('White Balance (CAT16)', 0.97);
      const t1 = performance.now();
      cur = bradfordCat16WhiteBalance(cur, cfg.color_temperature, cfg.color_tint);
      stageLatencies.cat16_wb = performance.now() - t1;
    }
  }

  await report('Complete', 1.0);
  const latencyMs = performance.now() - tStart;

  return {
    imageData: rgbToImageData(cur, alpha, isGrayscale),
    is_grayscale: isGrayscale,
    latency_ms: latencyMs,
    backend_name: activeBackend,
    mode_name: cfg.mode,
    faces_detected: facesDetected,
    diagnostics: diagResult,
    semantic_breakdown: semanticBreakdown,
    stage_latencies: stageLatencies,
    neural_fallback_used: neuralFallbackUsed,
  };
}
