export enum ProcessingMode {
  PURE_DSP = 'puredsp',
  NEURAL_AI = 'neural',
  HYBRID = 'hybrid',
}

export type SrStyle = 'photo' | 'anime' | 'manga';
export type PhotoSrModel =
  | 'realesr'
  | 'span'
  | 'nomos4x'
  | 'ultrasharp'
  | 'realplksr'
  | 'span2x'
  | 'nomos2x';
export type AnimeSrModel = 'animev3' | 'animesharp2x';
export type MangaSrModel = 'mangajanai2x' | 'mangajanai4x';
export type DenoiseMethod = 'swf' | 'swgf' | 'bayes';
export type PyramidMethod = 'band' | 'fast_llf';
export type SharpenMethod = 'cas' | 'rcas';
export type DehazeMethod = 'dcp' | 'cap';
export type ToneTransform = 'standard' | 'agx';
export type ColorSpaceMode = 'oklab' | 'okhsl' | 'jzazbz';
export type StyleProfile = 'photo' | 'anime' | 'manga';
export type OutputFormat = 'PNG' | 'JPEG' | 'WebP';
export type ViewMode = 'enhanced' | 'original' | 'split';
export type SidebarTab = 'Profiles' | 'Detail' | 'Clean' | 'Color' | 'Portrait' | 'Batch';

export const AUTO_STYLE_CONFIDENCE = 0.6;

export interface SemanticBreakdown {
  sky: number;
  foliage: number;
  skin: number;
  shadow: number;
  structure: number;
}

export interface DiagnosticsResult {
  noise_sigma: number;
  noise_category: string;
  chroma_noise_sigma: number;
  chroma_noise_category: string;
  blur_score: number;
  blur_category: string;
  entropy: number;
  dynamic_range: number;
  shadow_clipping: number;
  highlight_clipping: number;
  mean_luminance: number;
  backlight_ratio: number;
  backlight_detected: boolean;
  color_cast_kelvin: number;
  color_tint_offset: number;
  color_cast_name: string;
  haze_index: number;
  haze_detected: boolean;
  jpeg_blocking_score: number;
  jpeg_blocking_detected: boolean;
  piqe_score: number;
  piqe_category: string;
  fish_sharpness: number;
  fish_category: string;
  edge_to_texture?: number;
  gradient_smoothness?: number;
  suggested_style: StyleProfile;
  style_confidence: number;
  semantic_breakdown: Partial<SemanticBreakdown>;
  recommended_parameters: Partial<PipelineConfig>;
  explanations: string[];
}

export interface PipelineConfig {
  mode: ProcessingMode;
  enable_diagnostics: boolean;
  auto_tune: boolean;
  enable_dehaze: boolean;
  dehaze_method: DehazeMethod;
  dehaze_strength: number;
  enable_pyramid: boolean;
  pyramid_method: PyramidMethod;
  pyramid_micro_texture: number;
  pyramid_structure_boost: number;
  pyramid_dynamic_range: number;
  enable_semantic_guidance: boolean;
  scale: number;
  sharpen_method: SharpenMethod;
  sharpen_strength: number;
  enable_denoise: boolean;
  denoise_method: DenoiseMethod;
  denoise_intensity: number;
  enable_contrast: boolean;
  contrast_boost: number;
  brightness_shift: number;
  enable_local_tone: boolean;
  local_tone_strength: number;
  highlight_recovery: number;
  shadow_boost: number;
  tone_transform: ToneTransform;
  agx_punch: number;
  enable_zero_dce: boolean;
  zero_dce_strength: number;
  color_space: ColorSpaceMode;
  vibrance_boost: number;
  color_temperature: number;
  color_tint: number;
  depixel_strength: number;
  deblur_strength: number;
  portrait_smooth: number;
  eye_clarity: number;
  enable_fast_2x: boolean;
  sr_style: SrStyle;
  photo_sr_model: PhotoSrModel;
  anime_sr_model: AnimeSrModel;
  manga_sr_model: MangaSrModel;
  style_profile: StyleProfile | null;
  auto_style: boolean;
  enable_memory_guard: boolean;
  max_megapixels: number;
  output_format: OutputFormat;
}

export interface ProcessingResult {
  imageData: ImageData;
  is_grayscale: boolean;
  latency_ms: number;
  backend_name: string;
  mode_name: string;
  faces_detected: number;
  diagnostics: DiagnosticsResult | null;
  semantic_breakdown: Partial<SemanticBreakdown>;
  stage_latencies: Record<string, number>;
  neural_fallback_used: boolean;
}

export function createDefaultConfig(): PipelineConfig {
  return {
    mode: ProcessingMode.PURE_DSP,
    enable_diagnostics: true,
    auto_tune: false,
    enable_dehaze: false,
    dehaze_method: 'dcp',
    dehaze_strength: 0.5,
    enable_pyramid: true,
    pyramid_method: 'band',
    pyramid_micro_texture: 1.2,
    pyramid_structure_boost: 1.1,
    pyramid_dynamic_range: 0.0,
    enable_semantic_guidance: true,
    scale: 2.0,
    sharpen_method: 'rcas',
    sharpen_strength: 1.1,
    enable_denoise: true,
    denoise_method: 'swf',
    denoise_intensity: 40,
    enable_contrast: true,
    contrast_boost: 1.8,
    brightness_shift: 0,
    enable_local_tone: false,
    local_tone_strength: 0.5,
    highlight_recovery: 0.5,
    shadow_boost: 0.5,
    tone_transform: 'standard',
    agx_punch: 1.0,
    enable_zero_dce: false,
    zero_dce_strength: 0.75,
    color_space: 'oklab',
    vibrance_boost: 1.1,
    color_temperature: 0,
    color_tint: 0,
    depixel_strength: 0,
    deblur_strength: 0,
    portrait_smooth: 35,
    eye_clarity: 1.3,
    enable_fast_2x: false,
    sr_style: 'photo',
    photo_sr_model: 'realesr',
    anime_sr_model: 'animev3',
    manga_sr_model: 'mangajanai2x',
    style_profile: null,
    auto_style: false,
    enable_memory_guard: false,
    max_megapixels: 60.0,
    output_format: 'PNG',
  };
}

export const STYLE_PROFILES: Record<StyleProfile, Partial<PipelineConfig>> = {
  photo: {},
  anime: {
    enable_denoise: true,
    denoise_intensity: 25,
    pyramid_micro_texture: 1.05,
    pyramid_structure_boost: 1.15,
    sharpen_strength: 0.8,
    contrast_boost: 1.5,
    vibrance_boost: 1.08,
    portrait_smooth: 0,
    eye_clarity: 1.0,
  },
  manga: {
    enable_denoise: false,
    denoise_intensity: 15,
    enable_contrast: false,
    contrast_boost: 1.0,
    vibrance_boost: 1.0,
    pyramid_micro_texture: 1.0,
    pyramid_structure_boost: 1.05,
    sharpen_strength: 0.7,
    enable_semantic_guidance: false,
    enable_local_tone: false,
    portrait_smooth: 0,
    eye_clarity: 1.0,
  },
};

export function applyStyleProfile(
  cfg: PipelineConfig,
  explicitFields?: Set<keyof PipelineConfig>
): PipelineConfig {
  const key: StyleProfile = cfg.style_profile ?? cfg.sr_style;
  const profile = STYLE_PROFILES[key];
  if (!profile || Object.keys(profile).length === 0) {
    return cfg;
  }
  const defaults = createDefaultConfig();
  const out: PipelineConfig = { ...cfg };
  for (const field of Object.keys(profile) as (keyof PipelineConfig)[]) {
    if (explicitFields && explicitFields.has(field)) continue;
    if (out[field] === defaults[field]) {
      (out as unknown as Record<string, unknown>)[field] = profile[field];
    }
  }
  return out;
}

export const PRESET_SUMMARIES: Record<string, string> = {
  balanced: 'All-around RCAS clarity, light SWGF cleanup, and gentle Oklab vibrance.',
  portrait: 'Natural SWGF skin smoothing, YuNet eye clarity, Okhsl skin tones & AgX rolloff.',
  landscape: 'Fast LLF local contrast, subtle CAP dehaze, AgX sky rolloff & JzAzBz depth.',
  'low-light': 'Zero-DCE curve lift, BayesShrink denoise, AgX highlights & shadow detail.',
  art: 'Clean anime/illustration scaling with Okhsl color, crisp lineart & smooth fills.',
  manga: 'Crisp ink lines & screentone preservation with gentle anti-aliasing.',
  fast: 'Lightweight DSP + 2× fast path with heavy stages bypassed.',
  document: 'Clean edge sharpening for scanned pages and readable text without clipping.',
  vintage: 'Soft warm AgX filmic curve with gentle shadow lift & organic micro-contrast.',
  'compression-fix': 'Subpixel depixelization, mild deblur & BayesShrink block cleanup.',
  cinema: 'Filmic AgX punch curve, Fast LLF depth & JzAzBz color rendition.',
  macro: 'Fine surface micro-texture, mild deblur & Fast LLF tonal depth.',
  'pixel-art': 'Minimal sharpening with contrast/pyramid off to keep hard pixel edges.',
  'golden-hour': 'Warm sunset highlights protected by AgX & JzAzBz color balance.',
  astro: 'Low-halo wavelet denoise & deep-sky contrast for night stars.',
  underwater: 'CAP turbidity clearing paired with red/warm white-balance recovery.',
  wildlife: 'Crisp fur & feather micro-texture with Fast LLF local depth.',
  architecture: 'Clean geometric contours, subtle CAP dehaze & AgX window recovery.',
  street: 'Punchy Fast LLF contours with AgX contrast for candid scenes.',
  'film-noir': 'Dramatic AgX contrast curve with crisp grain-free structure.',
};

export const PRESETS: Record<string, Partial<PipelineConfig>> = {
  balanced: {
    sharpen_method: 'rcas',
    sharpen_strength: 1.02,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 28,
    enable_contrast: true,
    contrast_boost: 1.6,
    brightness_shift: 0,
    color_space: 'oklab',
    vibrance_boost: 1.08,
    color_temperature: 0,
    portrait_smooth: 26,
    eye_clarity: 1.25,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'band',
    pyramid_micro_texture: 1.15,
    pyramid_structure_boost: 1.08,
    enable_semantic_guidance: true,
    enable_local_tone: false,
    tone_transform: 'standard',
    agx_punch: 1.0,
    enable_zero_dce: false,
  },
  portrait: {
    sharpen_method: 'rcas',
    sharpen_strength: 0.82,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 34,
    enable_contrast: true,
    contrast_boost: 1.45,
    brightness_shift: 2,
    enable_local_tone: true,
    local_tone_strength: 0.34,
    highlight_recovery: 0.58,
    shadow_boost: 0.44,
    tone_transform: 'agx',
    agx_punch: 0.96,
    color_space: 'okhsl',
    vibrance_boost: 1.06,
    color_temperature: 2,
    portrait_smooth: 44,
    eye_clarity: 1.4,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'band',
    pyramid_micro_texture: 1.06,
    pyramid_structure_boost: 1.05,
    enable_semantic_guidance: true,
    enable_zero_dce: false,
  },
  landscape: {
    sharpen_method: 'rcas',
    sharpen_strength: 1.18,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 24,
    enable_contrast: true,
    contrast_boost: 1.85,
    brightness_shift: 0,
    color_space: 'jzazbz',
    vibrance_boost: 1.14,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: true,
    dehaze_method: 'cap',
    dehaze_strength: 0.42,
    enable_pyramid: true,
    pyramid_method: 'fast_llf',
    pyramid_micro_texture: 1.24,
    pyramid_structure_boost: 1.18,
    pyramid_dynamic_range: 0.18,
    enable_semantic_guidance: true,
    enable_local_tone: true,
    local_tone_strength: 0.44,
    highlight_recovery: 0.7,
    shadow_boost: 0.42,
    tone_transform: 'agx',
    agx_punch: 1.04,
    enable_zero_dce: false,
  },
  'low-light': {
    sharpen_method: 'rcas',
    sharpen_strength: 0.84,
    enable_denoise: true,
    denoise_method: 'bayes',
    denoise_intensity: 58,
    enable_contrast: true,
    contrast_boost: 1.8,
    brightness_shift: 4,
    tone_transform: 'agx',
    agx_punch: 1.04,
    color_space: 'jzazbz',
    vibrance_boost: 1.06,
    color_temperature: -2,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'band',
    pyramid_micro_texture: 1.06,
    pyramid_structure_boost: 1.1,
    enable_semantic_guidance: true,
    enable_local_tone: true,
    local_tone_strength: 0.52,
    highlight_recovery: 0.48,
    shadow_boost: 0.65,
    enable_zero_dce: true,
    zero_dce_strength: 0.58,
  },
  art: {
    sharpen_method: 'rcas',
    sharpen_strength: 0.95,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 20,
    enable_contrast: true,
    contrast_boost: 1.32,
    brightness_shift: 0,
    color_space: 'okhsl',
    vibrance_boost: 1.1,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'band',
    pyramid_micro_texture: 1.08,
    pyramid_structure_boost: 1.18,
    enable_semantic_guidance: false,
    enable_local_tone: false,
    tone_transform: 'standard',
    enable_zero_dce: false,
    sr_style: 'anime',
  },
  manga: {
    sharpen_method: 'cas',
    sharpen_strength: 0.75,
    enable_denoise: false,
    denoise_intensity: 10,
    enable_contrast: false,
    contrast_boost: 1.0,
    brightness_shift: 0,
    color_space: 'oklab',
    vibrance_boost: 1.0,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'band',
    pyramid_micro_texture: 1.0,
    pyramid_structure_boost: 1.12,
    pyramid_dynamic_range: 0.0,
    enable_semantic_guidance: false,
    enable_local_tone: false,
    tone_transform: 'standard',
    depixel_strength: 20,
    enable_zero_dce: false,
    sr_style: 'manga',
  },
  fast: {
    sharpen_method: 'cas',
    sharpen_strength: 0.85,
    enable_denoise: false,
    denoise_intensity: 20,
    enable_contrast: true,
    contrast_boost: 1.4,
    brightness_shift: 0,
    vibrance_boost: 1.05,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_diagnostics: false,
    auto_tune: false,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: false,
    pyramid_micro_texture: 1.0,
    pyramid_structure_boost: 1.0,
    pyramid_dynamic_range: 0.0,
    enable_semantic_guidance: false,
    enable_local_tone: false,
    tone_transform: 'standard',
    enable_zero_dce: false,
    enable_fast_2x: true,
  },
  document: {
    sharpen_method: 'cas',
    sharpen_strength: 1.3,
    enable_denoise: false,
    denoise_intensity: 10,
    enable_contrast: true,
    contrast_boost: 2.1,
    brightness_shift: 4,
    color_space: 'oklab',
    vibrance_boost: 1.0,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'band',
    pyramid_micro_texture: 1.04,
    pyramid_structure_boost: 1.25,
    enable_semantic_guidance: false,
    enable_local_tone: false,
    tone_transform: 'standard',
    depixel_strength: 15,
    enable_zero_dce: false,
  },
  vintage: {
    sharpen_method: 'rcas',
    sharpen_strength: 0.8,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 34,
    enable_contrast: true,
    contrast_boost: 1.52,
    brightness_shift: 2,
    tone_transform: 'agx',
    agx_punch: 0.92,
    color_space: 'okhsl',
    vibrance_boost: 1.09,
    color_temperature: 6,
    color_tint: 2,
    portrait_smooth: 22,
    eye_clarity: 1.2,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'fast_llf',
    pyramid_micro_texture: 1.1,
    pyramid_structure_boost: 1.08,
    enable_semantic_guidance: true,
    enable_local_tone: true,
    local_tone_strength: 0.46,
    highlight_recovery: 0.56,
    shadow_boost: 0.52,
    enable_zero_dce: false,
  },
  'compression-fix': {
    sharpen_method: 'rcas',
    sharpen_strength: 0.76,
    enable_denoise: true,
    denoise_method: 'bayes',
    denoise_intensity: 44,
    enable_contrast: true,
    contrast_boost: 1.42,
    brightness_shift: 0,
    color_space: 'oklab',
    vibrance_boost: 1.05,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'band',
    pyramid_micro_texture: 1.02,
    pyramid_structure_boost: 1.08,
    enable_semantic_guidance: true,
    enable_local_tone: false,
    tone_transform: 'standard',
    depixel_strength: 68,
    deblur_strength: 12,
    enable_zero_dce: false,
  },
  cinema: {
    sharpen_method: 'rcas',
    sharpen_strength: 0.98,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 30,
    enable_contrast: true,
    contrast_boost: 1.65,
    brightness_shift: 0,
    tone_transform: 'agx',
    agx_punch: 1.14,
    color_space: 'jzazbz',
    vibrance_boost: 1.1,
    color_temperature: 0,
    portrait_smooth: 18,
    eye_clarity: 1.2,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'fast_llf',
    pyramid_micro_texture: 1.18,
    pyramid_structure_boost: 1.14,
    pyramid_dynamic_range: 0.18,
    enable_semantic_guidance: true,
    enable_local_tone: true,
    local_tone_strength: 0.52,
    highlight_recovery: 0.76,
    shadow_boost: 0.36,
    enable_zero_dce: false,
  },
  macro: {
    sharpen_method: 'rcas',
    sharpen_strength: 1.24,
    deblur_strength: 12,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 20,
    enable_contrast: true,
    contrast_boost: 1.72,
    brightness_shift: 0,
    color_space: 'jzazbz',
    vibrance_boost: 1.08,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'fast_llf',
    pyramid_micro_texture: 1.34,
    pyramid_structure_boost: 1.15,
    enable_semantic_guidance: true,
    enable_local_tone: true,
    local_tone_strength: 0.28,
    highlight_recovery: 0.4,
    shadow_boost: 0.3,
    enable_zero_dce: false,
  },
  'pixel-art': {
    sharpen_method: 'cas',
    sharpen_strength: 0.35,
    enable_denoise: false,
    denoise_intensity: 10,
    enable_contrast: false,
    contrast_boost: 1.0,
    brightness_shift: 0,
    vibrance_boost: 1.0,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: false,
    pyramid_micro_texture: 1.0,
    pyramid_structure_boost: 1.0,
    enable_semantic_guidance: false,
    enable_local_tone: false,
    tone_transform: 'standard',
    depixel_strength: 0,
    deblur_strength: 0,
    enable_zero_dce: false,
    sr_style: 'anime',
  },
  'golden-hour': {
    sharpen_method: 'rcas',
    sharpen_strength: 1.06,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 26,
    enable_contrast: true,
    contrast_boost: 1.62,
    brightness_shift: 1,
    tone_transform: 'agx',
    agx_punch: 1.06,
    color_space: 'jzazbz',
    vibrance_boost: 1.13,
    color_temperature: 12,
    color_tint: 3,
    portrait_smooth: 20,
    eye_clarity: 1.25,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'fast_llf',
    pyramid_micro_texture: 1.2,
    pyramid_structure_boost: 1.14,
    enable_semantic_guidance: true,
    enable_local_tone: true,
    local_tone_strength: 0.5,
    highlight_recovery: 0.74,
    shadow_boost: 0.44,
    enable_zero_dce: false,
  },
  astro: {
    sharpen_method: 'rcas',
    sharpen_strength: 0.62,
    enable_denoise: true,
    denoise_method: 'bayes',
    denoise_intensity: 48,
    enable_contrast: true,
    contrast_boost: 2.15,
    brightness_shift: 0,
    color_space: 'jzazbz',
    vibrance_boost: 1.12,
    color_temperature: -4,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'band',
    pyramid_micro_texture: 1.12,
    pyramid_structure_boost: 1.18,
    enable_semantic_guidance: false,
    enable_local_tone: true,
    local_tone_strength: 0.4,
    highlight_recovery: 0.25,
    shadow_boost: 0.22,
    enable_zero_dce: false,
  },
  underwater: {
    sharpen_method: 'rcas',
    sharpen_strength: 1.16,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 32,
    enable_contrast: true,
    contrast_boost: 1.82,
    brightness_shift: 2,
    color_space: 'okhsl',
    vibrance_boost: 1.15,
    color_temperature: 22,
    color_tint: -14,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: true,
    dehaze_method: 'cap',
    dehaze_strength: 0.62,
    enable_pyramid: true,
    pyramid_method: 'fast_llf',
    pyramid_micro_texture: 1.24,
    pyramid_structure_boost: 1.16,
    enable_semantic_guidance: true,
    enable_local_tone: true,
    local_tone_strength: 0.52,
    highlight_recovery: 0.42,
    shadow_boost: 0.56,
    enable_zero_dce: false,
  },
  wildlife: {
    sharpen_method: 'rcas',
    sharpen_strength: 1.22,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 24,
    enable_contrast: true,
    contrast_boost: 1.65,
    brightness_shift: 0,
    color_space: 'oklab',
    vibrance_boost: 1.08,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.25,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'fast_llf',
    pyramid_micro_texture: 1.36,
    pyramid_structure_boost: 1.15,
    enable_semantic_guidance: true,
    enable_local_tone: true,
    local_tone_strength: 0.25,
    highlight_recovery: 0.4,
    shadow_boost: 0.35,
    enable_zero_dce: false,
  },
  architecture: {
    sharpen_method: 'rcas',
    sharpen_strength: 1.15,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 24,
    enable_contrast: true,
    contrast_boost: 1.75,
    brightness_shift: 0,
    tone_transform: 'agx',
    agx_punch: 1.06,
    color_space: 'oklab',
    vibrance_boost: 1.08,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.0,
    enable_dehaze: true,
    dehaze_method: 'cap',
    dehaze_strength: 0.32,
    enable_pyramid: true,
    pyramid_method: 'fast_llf',
    pyramid_micro_texture: 1.22,
    pyramid_structure_boost: 1.2,
    enable_semantic_guidance: true,
    enable_local_tone: true,
    local_tone_strength: 0.5,
    highlight_recovery: 0.76,
    shadow_boost: 0.46,
    enable_zero_dce: false,
  },
  street: {
    sharpen_method: 'rcas',
    sharpen_strength: 1.18,
    enable_denoise: true,
    denoise_method: 'swgf',
    denoise_intensity: 20,
    enable_contrast: true,
    contrast_boost: 1.92,
    brightness_shift: 0,
    tone_transform: 'agx',
    agx_punch: 1.12,
    color_space: 'oklab',
    vibrance_boost: 1.03,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.1,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'fast_llf',
    pyramid_micro_texture: 1.24,
    pyramid_structure_boost: 1.26,
    enable_semantic_guidance: true,
    enable_local_tone: true,
    local_tone_strength: 0.4,
    highlight_recovery: 0.55,
    shadow_boost: 0.28,
    enable_zero_dce: false,
  },
  'film-noir': {
    sharpen_method: 'rcas',
    sharpen_strength: 1.1,
    enable_denoise: true,
    denoise_method: 'bayes',
    denoise_intensity: 24,
    enable_contrast: true,
    contrast_boost: 2.25,
    brightness_shift: 0,
    tone_transform: 'agx',
    agx_punch: 1.22,
    vibrance_boost: 1.0,
    color_temperature: 0,
    portrait_smooth: 0,
    eye_clarity: 1.2,
    enable_dehaze: false,
    dehaze_strength: 0.0,
    enable_pyramid: true,
    pyramid_method: 'band',
    pyramid_micro_texture: 1.16,
    pyramid_structure_boost: 1.26,
    enable_semantic_guidance: false,
    enable_local_tone: true,
    local_tone_strength: 0.44,
    highlight_recovery: 0.65,
    shadow_boost: 0.24,
    enable_zero_dce: false,
  },
};

export function getPresetLabel(name: string): string {
  return name.replace(/(^|[-\s])(\w)/g, (_, sep, ch) => sep + ch.toUpperCase());
}

export function getPresetConfig(
  presetName: string,
  baseConfig?: PipelineConfig
): PipelineConfig | null {
  const key = presetName.toLowerCase().trim();
  const preset = PRESETS[key];
  if (!preset) return null;
  const fresh = createDefaultConfig();
  if (baseConfig) {
    fresh.mode = baseConfig.mode;
    fresh.scale = baseConfig.scale;
    fresh.output_format = baseConfig.output_format;
    fresh.enable_memory_guard = baseConfig.enable_memory_guard;
    fresh.max_megapixels = baseConfig.max_megapixels;
    fresh.photo_sr_model = baseConfig.photo_sr_model;
    fresh.anime_sr_model = baseConfig.anime_sr_model;
    fresh.manga_sr_model = baseConfig.manga_sr_model;
    fresh.auto_style = baseConfig.auto_style;
  }
  return { ...fresh, ...preset };
}

export const MODE_LABEL_TO_ENUM: Record<string, ProcessingMode> = {
  PureDSP: ProcessingMode.PURE_DSP,
  'Neural AI': ProcessingMode.NEURAL_AI,
  Hybrid: ProcessingMode.HYBRID,
};

export const MODE_ENUM_TO_LABEL: Record<ProcessingMode, string> = {
  [ProcessingMode.PURE_DSP]: 'PureDSP',
  [ProcessingMode.NEURAL_AI]: 'Neural AI',
  [ProcessingMode.HYBRID]: 'Hybrid',
};
