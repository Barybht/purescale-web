import JSZip from 'jszip';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BatchEnhanceCard, BatchItem } from './components/BatchEnhanceCard';
import { DiagnosticsHUDCard } from './components/DiagnosticsHUDCard';
import { InteractiveCanvas, InteractiveCanvasHandle } from './components/InteractiveCanvas';
import { LabeledSlider } from './components/LabeledSlider';
import { NeuralModelsCard } from './components/NeuralModelsCard';
import { ParameterCard } from './components/ParameterCard';
import { PresetPicker } from './components/PresetPicker';
import { SegmentedOption } from './components/SegmentedOption';
import { SwitchToggle } from './components/SwitchToggle';
import { diagnoseImage } from './dsp/diagnostics';
import { PipelineCancelledError, runPureScalePipeline } from './dsp/pipeline';
import { extractSemanticBreakdown, extractSemanticMasks, SemanticMasks } from './dsp/semantic';
import { imageDataToRGB, RGBBuffer } from './dsp/utils';
import { abortActiveNeuralWork, invalidateNeuralSession } from './neural/engine';
import {
  downloadModel,
  formatBytes,
  listModelStatuses,
  MODEL_REGISTRY,
  ModelKey,
  ModelStatus,
} from './neural/models';
import {
  AnimeSrModel,
  AUTO_STYLE_CONFIDENCE,
  ColorSpaceMode,
  createDefaultConfig,
  DehazeMethod,
  DenoiseMethod,
  DiagnosticsResult,
  getPresetConfig,
  getPresetLabel,
  MangaSrModel,
  MODE_ENUM_TO_LABEL,
  MODE_LABEL_TO_ENUM,
  OutputFormat,
  PhotoSrModel,
  PipelineConfig,
  PRESET_SUMMARIES,
  PRESETS,
  ProcessingMode,
  PyramidMethod,
  SharpenMethod,
  SidebarTab,
  SrStyle,
  StyleProfile,
  ToneTransform,
  ViewMode,
} from './types/purescale';

const SIDEBAR_TABS: SidebarTab[] = ['Profiles', 'Detail', 'Clean', 'Color', 'Portrait', 'Batch'];
const TAB_TITLES: Record<SidebarTab, string> = {
  Profiles: 'Profiles & engine',
  Detail: 'Detail & pyramid',
  Clean: 'Clean & dehaze',
  Color: 'Color & tone',
  Portrait: 'Portrait retouching',
  Batch: 'Batch enhancing',
};
const VIEW_MODES: { label: string; value: ViewMode }[] = [
  { label: 'Enhanced', value: 'enhanced' },
  { label: 'Original', value: 'original' },
  { label: 'Split', value: 'split' },
];
const ENGINE_MODES = ['PureDSP', 'Neural AI', 'Hybrid'] as const;
type EngineModeLabel = (typeof ENGINE_MODES)[number];
const DEFAULTS = createDefaultConfig();
const PHOTO_MODEL_TO_KEY: Record<PhotoSrModel, ModelKey> = {
  realesr: 'photo',
  span: 'span',
  nomos4x: 'nomos4x',
  ultrasharp: 'ultrasharp',
  realplksr: 'realplksr',
  span2x: 'span2x',
  nomos2x: 'nomos2x',
};
const PHOTO_SR_OPTIONS: { id: PhotoSrModel; label: string; hint: string; tip: string }[] = [
  {
    id: 'realesr',
    label: 'ESRGAN 4×',
    hint: 'Real-ESRGAN x4plus (4.9 MB) — balanced everyday texture & cleanup.',
    tip: 'Real-ESRGAN x4plus — general photographic 4× super-resolution',
  },
  {
    id: 'span',
    label: 'SPAN 4×',
    hint: '4xPurePhoto-SPAN (1.7 MB) — ultra-fast lightweight photo enhancer.',
    tip: '4xPurePhoto-SPAN — ultra-compact 1.7 MB 4× photo enhancer',
  },
  {
    id: 'nomos4x',
    label: 'Nomos2 4×',
    hint: '4xNomos2 MoSR (17.3 MB) — crisp modern textures and clean gradients.',
    tip: '4xNomos2_hq_mosr — modern 4× MoSR photographic upscaler (17.3 MB)',
  },
  {
    id: 'ultrasharp',
    label: 'UltraSharp 4×',
    hint: '4x-UltraSharpV2 Lite (29.9 MB) — sharp renders, architecture & JPEG cleanup.',
    tip: '4x-UltraSharpV2 Lite — crisp 4× detail & compression artifact cleanup (29.9 MB)',
  },
  {
    id: 'realplksr',
    label: 'PLKSR 4×',
    hint: 'RealPLKSR 4× (29.7 MB) — large-kernel high fidelity in 256px tiles.',
    tip: 'RealPLKSR x4 — high-fidelity large-kernel restoration (29.7 MB)',
  },
  {
    id: 'span2x',
    label: 'SPAN 2×',
    hint: '2x-spanx2 (1.7 MB) — fast native 2× enlargement without hallucination.',
    tip: '2x-spanx2 — ultra-fast native 2× photo upscaler (1.7 MB)',
  },
  {
    id: 'nomos2x',
    label: 'NomosUni 2×',
    hint: '2xNomosUni Compact (2.4 MB) — native 2× scaling with JPEG & blur cleanup.',
    tip: '2xNomosUni compact OTF — native 2× photo & JPEG cleanup (2.4 MB)',
  },
];

const ANIME_MODEL_TO_KEY: Record<AnimeSrModel, ModelKey> = {
  animev3: 'anime',
  animesharp2x: 'animesharp2x',
};
const ANIME_SR_OPTIONS: { id: AnimeSrModel; label: string; hint: string; tip: string }[] = [
  {
    id: 'animev3',
    label: 'AnimeV3 4×',
    hint: 'RealESR-AnimeVideo v3 (2.5 MB) — crisp cel-shaded 4× illustration scaling.',
    tip: 'RealESR-AnimeVideo v3 — compact 4× anime & illustration upscaler (2.5 MB)',
  },
  {
    id: 'animesharp2x',
    label: 'AnimeSharp 2×',
    hint: '2x-AnimeSharpV2 MoSR (17.4 MB) — sharp native 2× outlines & digital art.',
    tip: '2x-AnimeSharpV2 MoSR — crisp native 2× anime & illustration model (17.4 MB)',
  },
];

const MANGA_MODEL_TO_KEY: Record<MangaSrModel, ModelKey> = {
  mangajanai2x: 'manga',
  mangajanai4x: 'manga4x',
};
const MANGA_SR_OPTIONS: { id: MangaSrModel; label: string; hint: string; tip: string }[] = [
  {
    id: 'mangajanai2x',
    label: 'MangaJaNai 2×',
    hint: '2x MangaJaNai 1400p V1 (67.2 MB) — dedicated 2× ink & halftone screentone SR.',
    tip: '2x_MangaJaNai_1400p_V1 — dedicated 2× manga linework & screentone upscaler (67.2 MB)',
  },
  {
    id: 'mangajanai4x',
    label: 'MangaJaNai 4×',
    hint: '4x MangaJaNai 1400p V1 (67.2 MB) — full 4× enlargement for low-res manga scans.',
    tip: '4x_MangaJaNai_1400p_V1 — dedicated 4× manga & comic scan upscaler (67.2 MB)',
  },
];

function findFirstCachedPhotoModel(statuses: Record<ModelKey, ModelStatus>): PhotoSrModel | null {
  for (const opt of PHOTO_SR_OPTIONS) {
    if (statuses[PHOTO_MODEL_TO_KEY[opt.id]]?.cached) return opt.id;
  }
  return null;
}

function findFirstCachedAnimeModel(statuses: Record<ModelKey, ModelStatus>): AnimeSrModel | null {
  for (const opt of ANIME_SR_OPTIONS) {
    if (statuses[ANIME_MODEL_TO_KEY[opt.id]]?.cached) return opt.id;
  }
  return null;
}

function findFirstCachedMangaModel(statuses: Record<ModelKey, ModelStatus>): MangaSrModel | null {
  for (const opt of MANGA_SR_OPTIONS) {
    if (statuses[MANGA_MODEL_TO_KEY[opt.id]]?.cached) return opt.id;
  }
  return null;
}

function reconcileConfigWithModels(
  cfg: PipelineConfig,
  statuses: Record<ModelKey, ModelStatus>
): PipelineConfig {
  const firstPhoto = findFirstCachedPhotoModel(statuses);
  const firstAnime = findFirstCachedAnimeModel(statuses);
  const firstManga = findFirstCachedMangaModel(statuses);
  const anySr = Boolean(firstPhoto || firstAnime || firstManga);
  const zeroDceCached = Boolean(statuses.zerodce?.cached);

  let next = cfg;
  const patch = (partial: Partial<PipelineConfig>) => {
    next = next === cfg ? { ...cfg, ...partial } : { ...next, ...partial };
  };

  if (!zeroDceCached && next.enable_zero_dce) {
    patch({ enable_zero_dce: false });
  }
  if (!anySr && next.mode !== ProcessingMode.PURE_DSP) {
    patch({ mode: ProcessingMode.PURE_DSP });
  }

  if (next.sr_style === 'photo') {
    if (!statuses[PHOTO_MODEL_TO_KEY[next.photo_sr_model]]?.cached) {
      if (firstPhoto) {
        patch({ photo_sr_model: firstPhoto });
      } else if (firstAnime) {
        patch({ sr_style: 'anime', anime_sr_model: firstAnime });
      } else if (firstManga) {
        patch({ sr_style: 'manga', manga_sr_model: firstManga });
      }
    }
  } else if (next.sr_style === 'anime') {
    if (!statuses[ANIME_MODEL_TO_KEY[next.anime_sr_model]]?.cached) {
      if (firstAnime) {
        patch({ anime_sr_model: firstAnime });
      } else if (firstPhoto) {
        patch({ sr_style: 'photo', photo_sr_model: firstPhoto });
      } else if (firstManga) {
        patch({ sr_style: 'manga', manga_sr_model: firstManga });
      }
    }
  } else if (next.sr_style === 'manga') {
    if (!statuses[MANGA_MODEL_TO_KEY[next.manga_sr_model]]?.cached) {
      if (firstManga) {
        patch({ manga_sr_model: firstManga });
      } else if (firstAnime) {
        patch({ sr_style: 'anime', anime_sr_model: firstAnime });
      } else if (firstPhoto) {
        patch({ sr_style: 'photo', photo_sr_model: firstPhoto });
      }
    }
  }

  return next;
}

function planAutoTuneDownloads(
  diag: DiagnosticsResult,
  cfg: PipelineConfig,
  statuses: Record<ModelKey, ModelStatus>,
  options?: { respectExplicitMode?: boolean }
): ModelKey[] {
  if (options?.respectExplicitMode && cfg.mode === ProcessingMode.PURE_DSP) {
    return [];
  }

  const needed: ModelKey[] = [];
  const rec = diag.recommended_parameters || {};

  // Zero-DCE runs when recommended for true low-light / backlit scenes
  if (rec.enable_zero_dce && !statuses.zerodce?.cached) {
    needed.push('zerodce');
  }

  // YuNet eye catchlight clarity runs in PureDSP and Hybrid modes for portraits/photos
  if (cfg.mode !== ProcessingMode.NEURAL_AI) {
    const smooth = rec.portrait_smooth ?? cfg.portrait_smooth;
    const eye = rec.eye_clarity ?? cfg.eye_clarity;
    const isPhotoLike =
      diag.suggested_style === 'photo' ||
      (diag.style_confidence < AUTO_STYLE_CONFIDENCE && cfg.sr_style === 'photo');
    const hasSkin = (diag.semantic_breakdown?.skin ?? 0) >= 0.05;
    if (isPhotoLike && smooth > 0 && eye > 1.01 && (rec.eye_clarity !== undefined || hasSkin)) {
      if (!statuses.yunet?.cached) needed.push('yunet');
    }
  }

  // Matching super-resolution model whenever scaling > 1x
  if (cfg.scale > 1.01) {
    const targetStyle: StyleProfile =
      diag.style_confidence >= AUTO_STYLE_CONFIDENCE ? diag.suggested_style : 'photo';
    if (targetStyle === 'manga' && !findFirstCachedMangaModel(statuses)) {
      needed.push(cfg.scale > 2.0 ? 'manga4x' : 'manga');
    } else if (targetStyle === 'anime' && !findFirstCachedAnimeModel(statuses)) {
      needed.push(cfg.scale <= 2.0 ? 'animesharp2x' : ANIME_MODEL_TO_KEY[cfg.anime_sr_model]);
    } else if (targetStyle === 'photo' && !findFirstCachedPhotoModel(statuses)) {
      needed.push(cfg.scale <= 2.0 ? 'span2x' : 'span');
    }
  }

  return Array.from(new Set(needed));
}

function planManualSrDownload(
  cfg: PipelineConfig,
  statuses: Record<ModelKey, ModelStatus>,
  explicitFields: Set<keyof PipelineConfig>
): { keys: ModelKey[]; patch: Partial<PipelineConfig> } {
  if (cfg.mode === ProcessingMode.PURE_DSP || cfg.scale <= 1.01) {
    return { keys: [], patch: {} };
  }
  if (cfg.sr_style === 'manga') {
    const explicitKey = MANGA_MODEL_TO_KEY[cfg.manga_sr_model];
    if (explicitFields.has('manga_sr_model')) {
      return statuses[explicitKey]?.cached ? { keys: [], patch: {} } : { keys: [explicitKey], patch: {} };
    }
    if (findFirstCachedMangaModel(statuses)) return { keys: [], patch: {} };
    const model: MangaSrModel = cfg.scale > 2.0 ? 'mangajanai4x' : 'mangajanai2x';
    return { keys: [MANGA_MODEL_TO_KEY[model]], patch: { manga_sr_model: model } };
  }
  if (cfg.sr_style === 'anime') {
    const explicitKey = ANIME_MODEL_TO_KEY[cfg.anime_sr_model];
    if (explicitFields.has('anime_sr_model')) {
      return statuses[explicitKey]?.cached ? { keys: [], patch: {} } : { keys: [explicitKey], patch: {} };
    }
    if (findFirstCachedAnimeModel(statuses)) return { keys: [], patch: {} };
    const model: AnimeSrModel = cfg.scale <= 2.0 ? 'animesharp2x' : cfg.anime_sr_model;
    return { keys: [ANIME_MODEL_TO_KEY[model]], patch: { anime_sr_model: model } };
  }
  const explicitKey = PHOTO_MODEL_TO_KEY[cfg.photo_sr_model];
  if (explicitFields.has('photo_sr_model')) {
    return statuses[explicitKey]?.cached ? { keys: [], patch: {} } : { keys: [explicitKey], patch: {} };
  }
  if (findFirstCachedPhotoModel(statuses)) return { keys: [], patch: {} };
  const model: PhotoSrModel = cfg.scale <= 2.0 ? 'span2x' : 'span';
  return { keys: [PHOTO_MODEL_TO_KEY[model]], patch: { photo_sr_model: model } };
}

const SHORTCUTS_HELP =
  'Ctrl+O  Open image\n' +
  'Ctrl+S  Save enhanced result\n' +
  'Ctrl+E  Run enhancement\n' +
  'Ctrl+A  Auto-Enhance from diagnostics\n' +
  'Ctrl+R / R  Reset parameters\n' +
  'Space  Cycle view mode\n' +
  'F  Fit image to viewport\n' +
  '1  Zoom to 100%\n' +
  '+ / -  Zoom in or out\n' +
  'V  Toggle full-screen viewer\n' +
  'Esc  Exit full-screen viewer\n' +
  'Double-click divider  Center split line';

function imageDataToCanvas(img: ImageData): HTMLCanvasElement {
  const c = document.createElement('canvas');
  c.width = img.width;
  c.height = img.height;
  const ctx = c.getContext('2d');
  if (!ctx) {
    throw new Error(`Browser could not allocate ${img.width}×${img.height} output canvas`);
  }
  ctx.putImageData(img, 0, 0);
  return c;
}

function formatToMimeExt(fmt: OutputFormat): { mime: string; ext: string; quality?: number } {
  if (fmt === 'JPEG') return { mime: 'image/jpeg', ext: 'jpg', quality: 0.95 };
  if (fmt === 'WebP') return { mime: 'image/webp', ext: 'webp', quality: 0.95 };
  return { mime: 'image/png', ext: 'png', quality: undefined };
}

const FORCED_OUTPUT_SUFFIX = '_purescale';

function dedupeFileName(name: string, used: Set<string>): string {
  if (!used.has(name)) {
    used.add(name);
    return name;
  }
  const dot = name.lastIndexOf('.');
  const stem = dot > 0 ? name.slice(0, dot) : name;
  const ext = dot > 0 ? name.slice(dot) : '';
  let n = 2;
  while (used.has(`${stem}_${n}${ext}`)) n++;
  const candidate = `${stem}_${n}${ext}`;
  used.add(candidate);
  return candidate;
}

function releaseCanvas(canvas: HTMLCanvasElement | null | undefined): void {
  if (!canvas) return;
  canvas.width = 0;
  canvas.height = 0;
}

async function decodeBlobToCanvas(blob: Blob): Promise<HTMLCanvasElement> {
  if (typeof createImageBitmap === 'function') {
    let bmp: ImageBitmap | null = null;
    try {
      bmp = await createImageBitmap(blob);
      const c = document.createElement('canvas');
      c.width = bmp.width;
      c.height = bmp.height;
      const ctx = c.getContext('2d');
      if (ctx && c.width > 0 && c.height > 0) {
        ctx.drawImage(bmp, 0, 0);
        return c;
      }
      releaseCanvas(c);
    } catch {
      // Fall back to HTMLImageElement decoder below
    } finally {
      bmp?.close();
    }
  }
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    img.onload = () => {
      img.onload = null;
      img.onerror = null;
      const c = document.createElement('canvas');
      c.width = img.naturalWidth || img.width;
      c.height = img.naturalHeight || img.height;
      const ctx = c.getContext('2d');
      if (!ctx || c.width <= 0 || c.height <= 0) {
        releaseCanvas(c);
        URL.revokeObjectURL(url);
        reject(new Error('Failed to decode image dimensions'));
        return;
      }
      try {
        ctx.drawImage(img, 0, 0);
        URL.revokeObjectURL(url);
        resolve(c);
      } catch (err) {
        releaseCanvas(c);
        URL.revokeObjectURL(url);
        reject(err instanceof Error ? err : new Error('Failed to draw image'));
      }
    };
    img.onerror = () => {
      img.onload = null;
      img.onerror = null;
      URL.revokeObjectURL(url);
      reject(new Error('Unsupported or corrupted image file'));
    };
    img.src = url;
  });
}

async function createCompactThumbUrl(file: Blob, maxSide = 320): Promise<string | null> {
  if (typeof createImageBitmap !== 'function') return null;
  let bmp: ImageBitmap | null = null;
  const c = document.createElement('canvas');
  try {
    bmp = await createImageBitmap(file);
    const srcW = bmp.width;
    const srcH = bmp.height;
    if (srcW <= 0 || srcH <= 0) return null;
    if (Math.max(srcW, srcH) <= maxSide) return null;
    const scale = maxSide / Math.max(srcW, srcH);
    c.width = Math.max(1, Math.round(srcW * scale));
    c.height = Math.max(1, Math.round(srcH * scale));
    const ctx = c.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(bmp, 0, 0, c.width, c.height);
    const thumbBlob = await new Promise<Blob | null>((resolve) => {
      c.toBlob((b) => resolve(b), 'image/jpeg', 0.82);
    });
    return thumbBlob ? URL.createObjectURL(thumbBlob) : null;
  } catch {
    return null;
  } finally {
    bmp?.close();
    releaseCanvas(c);
  }
}

async function canvasToBlob(canvas: HTMLCanvasElement, fmt: OutputFormat): Promise<{ blob: Blob; ext: string }> {
  const { mime, ext, quality } = formatToMimeExt(fmt);
  const blob = await new Promise<Blob | null>((resolve) => {
    canvas.toBlob((b) => resolve(b), mime, quality);
  });
  if (blob) return { blob, ext };
  if (fmt === 'WebP') {
    const pngFallback = await new Promise<Blob | null>((resolve) => {
      canvas.toBlob((b) => resolve(b), 'image/png');
    });
    if (pngFallback) return { blob: pngFallback, ext: 'png' };
  }
  throw new Error(
    `Failed to encode ${canvas.width}×${canvas.height} ${fmt} output — reduce scale or switch format to JPEG`
  );
}

function TabIcon({ tab }: { tab: SidebarTab }) {
  const props = {
    width: 20,
    height: 20,
    viewBox: '0 0 24 24',
    fill: 'none',
    stroke: 'currentColor',
    strokeWidth: 2,
    strokeLinecap: 'round' as const,
    strokeLinejoin: 'round' as const,
    'aria-hidden': true,
  };
  switch (tab) {
    case 'Profiles':
      return (
        <svg {...props}>
          <line x1="4" y1="21" x2="4" y2="14" />
          <line x1="4" y1="10" x2="4" y2="3" />
          <line x1="12" y1="21" x2="12" y2="12" />
          <line x1="12" y1="8" x2="12" y2="3" />
          <line x1="20" y1="21" x2="20" y2="16" />
          <line x1="20" y1="12" x2="20" y2="3" />
          <line x1="1" y1="14" x2="7" y2="14" />
          <line x1="9" y1="8" x2="15" y2="8" />
          <line x1="17" y1="16" x2="23" y2="16" />
        </svg>
      );
    case 'Detail':
      return (
        <svg {...props}>
          <polygon points="12 2 2 7 12 12 22 7 12 2" />
          <polyline points="2 17 12 22 22 17" />
          <polyline points="2 12 12 17 22 12" />
        </svg>
      );
    case 'Clean':
      return (
        <svg {...props}>
          <path d="M12 3l1.9 5.8a2 2 0 0 0 1.3 1.3L21 12l-5.8 1.9a2 2 0 0 0-1.3 1.3L12 21l-1.9-5.8a2 2 0 0 0-1.3-1.3L3 12l5.8-1.9a2 2 0 0 0 1.3-1.3L12 3z" />
        </svg>
      );
    case 'Color':
      return (
        <svg {...props}>
          <circle cx="13.5" cy="6.5" r=".5" fill="currentColor" />
          <circle cx="17.5" cy="10.5" r=".5" fill="currentColor" />
          <circle cx="8.5" cy="7.5" r=".5" fill="currentColor" />
          <circle cx="6.5" cy="12.5" r=".5" fill="currentColor" />
          <path d="M12 2C6.5 2 2 6.5 2 12s4.5 10 10 10c.9 0 1.6-.7 1.6-1.6 0-.4-.2-.8-.4-1.1-.3-.3-.4-.7-.4-1.1 0-.9.7-1.6 1.6-1.6H16c3.3 0 6-2.7 6-6 0-4.9-4.5-8.6-10-8.6z" />
        </svg>
      );
    case 'Portrait':
      return (
        <svg {...props}>
          <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2" />
          <circle cx="12" cy="7" r="4" />
        </svg>
      );
    case 'Batch':
      return (
        <svg {...props}>
          <rect x="3" y="7" width="14" height="14" rx="2.5" />
          <path d="M7 7V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-2" />
          <circle cx="8" cy="12" r="1.3" />
          <path d="M17 17l-3.5-3.5L9 18" />
        </svg>
      );
  }
}

export default function App() {
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    try {
      const saved = localStorage.getItem('purescale-theme');
      return saved === 'light' ? 'light' : 'dark';
    } catch {
      return 'dark';
    }
  });
  const [config, setConfig] = useState<PipelineConfig>(() => createDefaultConfig());
  const [presetLabel, setPresetLabel] = useState('Balanced');
  const [activeTab, setActiveTab] = useState<SidebarTab>('Profiles');
  const [viewMode, setViewMode] = useState<ViewMode>('enhanced');
  const [splitPos, setSplitPos] = useState(0.5);
  const [zoomText, setZoomText] = useState('Fit · 100%');

  const [origImageData, setOrigImageData] = useState<ImageData | null>(null);
  const [origCanvas, setOrigCanvas] = useState<HTMLCanvasElement | null>(null);
  const [enhCanvas, setEnhCanvas] = useState<HTMLCanvasElement | null>(null);
  const [fileName, setFileName] = useState<string>('purescale_output');

  const [diagnostics, setDiagnostics] = useState<DiagnosticsResult | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [statusText, setStatusText] = useState('Ready. Open or drop an image to begin.');
  const [progress, setProgress] = useState(0);
  const [helpModal, setHelpModal] = useState<{ title: string; text: string } | null>(null);
  const [presetOpen, setPresetOpen] = useState(false);
  const [modelRefreshSignal, setModelRefreshSignal] = useState(0);
  const [inspectorScrolled, setInspectorScrolled] = useState(false);
  const [mobileSheetOpen, setMobileSheetOpen] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [modelStatuses, setModelStatuses] = useState<Record<ModelKey, ModelStatus> | null>(null);
  const [inlineDlKey, setInlineDlKey] = useState<ModelKey | null>(null);
  const [inlineDlPct, setInlineDlPct] = useState(0);
  const [cardDlRatio, setCardDlRatio] = useState<number | null>(null);
  const [zipProgress, setZipProgress] = useState(0);
  const [batchItems, setBatchItems] = useState<BatchItem[]>([]);
  const [batchAutoTune, setBatchAutoTune] = useState(true);
  const [isBatchRunning, setIsBatchRunning] = useState(false);
  const [isZipping, setIsZipping] = useState(false);
  const [batchPreviewId, setBatchPreviewId] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);
  const canvasRef = useRef<InteractiveCanvasHandle>(null);
  const inspectorScrollRef = useRef<HTMLDivElement>(null);
  const mountedRef = useRef(true);
  const origCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const enhCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Release replaced GPU canvas backing stores once React has committed the new reference
  useEffect(() => {
    const prev = origCanvasRef.current;
    origCanvasRef.current = origCanvas;
    if (prev && prev !== origCanvas) {
      releaseCanvas(prev);
    }
  }, [origCanvas]);

  useEffect(() => {
    const prev = enhCanvasRef.current;
    enhCanvasRef.current = enhCanvas;
    if (prev && prev !== enhCanvas) {
      releaseCanvas(prev);
    }
  }, [enhCanvas]);
  const cancelRef = useRef(false);
  const batchCancelRef = useRef(false);
  const batchItemsRef = useRef<BatchItem[]>([]);
  batchItemsRef.current = batchItems;
  const diagGenRef = useRef(0);
  const diagTimerRef = useRef<number | null>(null);
  const loadGenRef = useRef(0);
  const previewGenRef = useRef(0);
  const pendingLoadUrlRef = useRef<string | null>(null);
  const revokeTimersRef = useRef<Map<number, string>>(new Map());
  const thumbQueueRef = useRef<{ id: string; file: File; epoch: number }[]>([]);
  const thumbWorkerRunningRef = useRef(false);
  const batchEpochRef = useRef(0);
  const explicitFieldsRef = useRef<Set<keyof PipelineConfig>>(new Set());
  const splitScrubCleanupRef = useRef<(() => void) | null>(null);

  const clearDiagTimer = useCallback(() => {
    if (diagTimerRef.current !== null) {
      window.clearTimeout(diagTimerRef.current);
      diagTimerRef.current = null;
    }
  }, []);

  const revokeObjectUrlSoon = useCallback((url: string, delayMs = 2500) => {
    if (!url) return;
    if (!mountedRef.current || delayMs <= 0) {
      URL.revokeObjectURL(url);
      return;
    }
    const timer = window.setTimeout(() => {
      revokeTimersRef.current.delete(timer);
      URL.revokeObjectURL(url);
    }, delayMs);
    revokeTimersRef.current.set(timer, url);
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      clearDiagTimer();
      splitScrubCleanupRef.current?.();
      if (pendingLoadUrlRef.current) {
        URL.revokeObjectURL(pendingLoadUrlRef.current);
        pendingLoadUrlRef.current = null;
      }
      for (const [timer, url] of revokeTimersRef.current) {
        window.clearTimeout(timer);
        URL.revokeObjectURL(url);
      }
      revokeTimersRef.current.clear();
      thumbQueueRef.current.length = 0;
      for (const item of batchItemsRef.current) {
        URL.revokeObjectURL(item.thumbUrl);
      }
      releaseCanvas(origCanvasRef.current);
      releaseCanvas(enhCanvasRef.current);
      abortActiveNeuralWork();
    };
  }, [clearDiagTimer]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    const metaTheme = document.querySelector('meta[name="theme-color"]');
    if (metaTheme) {
      metaTheme.setAttribute('content', theme === 'dark' ? '#10131b' : '#f5f7fc');
    }
    try {
      localStorage.setItem('purescale-theme', theme);
    } catch {
      // ignore storage quota / privacy errors
    }
  }, [theme]);

  useEffect(() => {
    let active = true;
    void listModelStatuses().then((map) => {
      if (!active) return;
      setModelStatuses(map);
      setConfig((prev) => reconcileConfigWithModels(prev, map));
    });
    return () => {
      active = false;
    };
  }, [modelRefreshSignal]);

  const handleModelCacheChange = useCallback((statuses: Record<ModelKey, ModelStatus>) => {
    setModelStatuses(statuses);
    setConfig((prev) => reconcileConfigWithModels(prev, statuses));
  }, []);

  const presetNames = useMemo(() => Object.keys(PRESETS).map(getPresetLabel), []);
  const modeLabel = MODE_ENUM_TO_LABEL[config.mode];
  const isPureDSP = config.mode === ProcessingMode.PURE_DSP;
  const isNeuralOnly = config.mode === ProcessingMode.NEURAL_AI;
  const dspControlsEnabled = !isNeuralOnly && !isProcessing;
  const neuralControlsEnabled = !isPureDSP && !isProcessing;
  const isModelCached = useCallback(
    (key: ModelKey) => Boolean(modelStatuses?.[key]?.cached),
    [modelStatuses]
  );
  const anyPhotoSrCached =
    isModelCached('photo') ||
    isModelCached('span') ||
    isModelCached('nomos4x') ||
    isModelCached('ultrasharp') ||
    isModelCached('realplksr') ||
    isModelCached('span2x') ||
    isModelCached('nomos2x');
  const animeSrCached = isModelCached('anime') || isModelCached('animesharp2x');
  const mangaSrCached = isModelCached('manga') || isModelCached('manga4x');
  const anySrCached = anyPhotoSrCached || animeSrCached || mangaSrCached;
  const zeroDceCached = isModelCached('zerodce');
  const yunetCached = isModelCached('yunet');

  const updateConfig = useCallback(
    <K extends keyof PipelineConfig>(key: K, value: PipelineConfig[K]) => {
      explicitFieldsRef.current.add(key);
      setConfig((prev) => ({ ...prev, [key]: value }));
    },
    []
  );

  const showHelp = useCallback((title: string, text: string) => {
    setHelpModal({ title, text });
  }, []);

  const handleZoomChange = useCallback((zoom: number, isFit: boolean) => {
    const pct = Math.round(zoom * 100);
    setZoomText(isFit ? `Fit · ${pct}%` : `${pct}%`);
  }, []);

  const loadFile = useCallback(
    (file: File) => {
      const lGen = ++loadGenRef.current;
      ++previewGenRef.current;
      clearDiagTimer();
      ++diagGenRef.current;
      if (pendingLoadUrlRef.current) {
        URL.revokeObjectURL(pendingLoadUrlRef.current);
        pendingLoadUrlRef.current = null;
      }
      const url = URL.createObjectURL(file);
      pendingLoadUrlRef.current = url;
      const img = new Image();
      img.onload = () => {
        img.onload = null;
        img.onerror = null;
        if (pendingLoadUrlRef.current === url) pendingLoadUrlRef.current = null;
        URL.revokeObjectURL(url);
        if (!mountedRef.current || loadGenRef.current !== lGen) return;

        const c = document.createElement('canvas');
        c.width = img.naturalWidth;
        c.height = img.naturalHeight;
        const ctx = c.getContext('2d');
        if (!ctx || c.width <= 0 || c.height <= 0) {
          releaseCanvas(c);
          setStatusText(`Failed to decode image dimensions: ${file.name}`);
          return;
        }
        let data: ImageData;
        try {
          ctx.drawImage(img, 0, 0);
          data = ctx.getImageData(0, 0, c.width, c.height);
        } catch {
          releaseCanvas(c);
          setStatusText(`Failed to decode image: ${file.name}`);
          return;
        }

        setOrigImageData(data);
        setOrigCanvas(c);
        setEnhCanvas(null);
        setViewMode('original');
        setFileName(file.name.replace(/\.[^.]+$/, '') || 'purescale_output');
        setDiagnostics(null);
        setProgress(0);
        setStatusText(`Loaded ${file.name} (${c.width} × ${c.height}). Analyzing signal…`);

        const gen = ++diagGenRef.current;
        clearDiagTimer();
        diagTimerRef.current = window.setTimeout(() => {
          diagTimerRef.current = null;
          if (!mountedRef.current || diagGenRef.current !== gen) return;
          try {
            const { rgb } = imageDataToRGB(data);
            const breakdown = extractSemanticBreakdown(rgb);
            const diag = diagnoseImage(rgb, breakdown);
            if (!mountedRef.current || diagGenRef.current !== gen) return;
            setDiagnostics(diag);
            setStatusText(
              `Ready · ${c.width} × ${c.height} · noise σ ${diag.noise_sigma.toFixed(1)}, blur ${diag.blur_score.toFixed(2)}, haze ${diag.haze_index.toFixed(2)}`
            );
          } catch (err) {
            if (!mountedRef.current || diagGenRef.current !== gen) return;
            setStatusText(`Loaded ${file.name} (${c.width} × ${c.height}). Diagnostics unavailable.`);
            console.error(err);
          }
        }, 20);
      };
      img.onerror = () => {
        img.onload = null;
        img.onerror = null;
        if (pendingLoadUrlRef.current === url) pendingLoadUrlRef.current = null;
        URL.revokeObjectURL(url);
        if (!mountedRef.current || loadGenRef.current !== lGen) return;
        setStatusText(`Failed to decode image: ${file.name}`);
      };
      img.src = url;
    },
    [clearDiagTimer]
  );

  const openFileDialog = useCallback(() => {
    if (!isProcessing) fileInputRef.current?.click();
  }, [isProcessing]);

  const activeNeuralModelKey: ModelKey =
    config.sr_style === 'manga'
      ? MANGA_MODEL_TO_KEY[config.manga_sr_model]
      : config.sr_style === 'anime'
        ? ANIME_MODEL_TO_KEY[config.anime_sr_model]
        : PHOTO_MODEL_TO_KEY[config.photo_sr_model];
  const activeSrCached = isModelCached(activeNeuralModelKey);

  const showModelHelp = useCallback(
    (key: ModelKey) => {
      const spec = MODEL_REGISTRY[key];
      const scaleLine = spec.nativeScale > 1 ? `Native scale: ${spec.nativeScale}×` : 'Native scale: 1× (in-place)';
      const tileLine = spec.fixedTileSize
        ? `\nTiling: Fixed ${spec.fixedTileSize}×${spec.fixedTileSize} reflect-padded tiles`
        : '';
      showHelp(
        spec.label,
        `${spec.description}\n\n` +
          `Best for: ${spec.bestFor}\n\n` +
          `Model: ${spec.modelName}\n` +
          `Task: ${spec.task}\n` +
          `${scaleLine}\n` +
          `Size: ~${formatBytes(spec.approxBytes)}\n` +
          `License: ${spec.license}${tileLine}`
      );
    },
    [showHelp]
  );

  const showActiveModelHelp = useCallback(() => {
    showModelHelp(activeNeuralModelKey);
  }, [activeNeuralModelKey, showModelHelp]);

  const handleInlineModelDownload = useCallback(
    async (key: ModelKey) => {
      if (isProcessing || inlineDlKey) return;
      const spec = MODEL_REGISTRY[key];
      setInlineDlKey(key);
      setInlineDlPct(0);
      setStatusText(`Downloading ${spec.label} (${formatBytes(spec.approxBytes)})…`);
      try {
        await downloadModel(key, (ratio) => setInlineDlPct(Math.round(ratio * 100)));
        invalidateNeuralSession(key);
        setModelRefreshSignal((n) => n + 1);
        setStatusText(`Cached ${spec.label} in browser storage.`);
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setStatusText(`${spec.label} download failed: ${msg}`);
        showHelp('Download failed', msg);
      } finally {
        setInlineDlKey(null);
        setInlineDlPct(0);
      }
    },
    [isProcessing, inlineDlKey, showHelp]
  );

  const executeEnhancement = useCallback(
    async (
      runConfig: PipelineConfig,
      options?: {
        statusesOverride?: Record<ModelKey, ModelStatus>;
        skipLockCheck?: boolean;
        progressBase?: number;
        progressSpan?: number;
      }
    ) => {
      if (!origImageData || (!options?.skipLockCheck && isProcessing)) return;
      if (!options?.skipLockCheck) {
        cancelRef.current = false;
        setIsProcessing(true);
      }
      const base = options?.progressBase ?? 0;
      const span = options?.progressSpan ?? 1;
      setProgress(Math.max(0.02, base));
      setStatusText('Starting enhancement pipeline…');

      try {
        const activeStatuses = options?.statusesOverride ?? modelStatuses;
        const canZeroDce = activeStatuses ? Boolean(activeStatuses.zerodce?.cached) : zeroDceCached;
        const canYunet = activeStatuses ? Boolean(activeStatuses.yunet?.cached) : yunetCached;
        const baseSafe: PipelineConfig = {
          ...runConfig,
          enable_zero_dce: canZeroDce && runConfig.enable_zero_dce,
          eye_clarity: canYunet ? runConfig.eye_clarity : 1.0,
        };
        const safeConfig = activeStatuses ? reconcileConfigWithModels(baseSafe, activeStatuses) : baseSafe;
        const res = await runPureScalePipeline(origImageData, safeConfig, {
          progress: (stage, ratio) => {
            setStatusText(stage);
            setProgress(Math.max(0, Math.min(1, base + ratio * span)));
          },
          shouldCancel: () => cancelRef.current,
          explicitFields: explicitFieldsRef.current,
        });
        const outCanvas = imageDataToCanvas(res.imageData);
        setEnhCanvas(outCanvas);
        if (res.diagnostics) setDiagnostics(res.diagnostics);
        setSplitPos(0.5);
        setViewMode('split');
        setModelRefreshSignal((n) => n + 1);
        const facesNote = res.faces_detected > 0 ? ` · ${res.faces_detected} face${res.faces_detected === 1 ? '' : 's'}` : '';
        const backendLabel = res.neural_fallback_used ? 'PureDSP fallback' : res.backend_name;
        const fallbackNote = res.neural_fallback_used ? ' · model unavailable' : '';
        setStatusText(
          `Done in ${(res.latency_ms / 1000).toFixed(2)}s · ${backendLabel} · ${outCanvas.width} × ${outCanvas.height}${facesNote}${fallbackNote}`
        );
        setProgress(1.0);
      } catch (err) {
        if (err instanceof PipelineCancelledError) {
          setStatusText('Enhancement cancelled.');
          setProgress(0);
        } else {
          const msg = err instanceof Error ? err.message : String(err);
          setStatusText(`Error: ${msg}`);
          setProgress(0);
          showHelp('Enhancement error', msg);
        }
      } finally {
        setIsProcessing(false);
        cancelRef.current = false;
      }
    },
    [origImageData, isProcessing, zeroDceCached, yunetCached, modelStatuses, showHelp]
  );

  const ensureAutoTuneModels = useCallback(
    async (
      keys: ModelKey[],
      opts?: {
        onProgress?: (label: string, overallRatio: number, pct: number) => void;
        shouldCancel?: () => boolean;
      }
    ): Promise<{
      statuses: Record<ModelKey, ModelStatus>;
      downloaded: ModelKey[];
      failed: ModelKey[];
      cancelled: boolean;
    }> => {
      let current = await listModelStatuses();
      const missing = keys.filter((k) => !current[k]?.cached);
      const downloaded: ModelKey[] = [];
      const failed: ModelKey[] = [];

      if (missing.length === 0) {
        setModelStatuses(current);
        return { statuses: current, downloaded, failed, cancelled: false };
      }

      for (let i = 0; i < missing.length; i++) {
        if (opts?.shouldCancel?.()) {
          current = await listModelStatuses();
          setModelStatuses(current);
          if (downloaded.length > 0) setModelRefreshSignal((n) => n + 1);
          return { statuses: current, downloaded, failed, cancelled: true };
        }
        const key = missing[i];
        const spec = MODEL_REGISTRY[key];
        opts?.onProgress?.(spec.label, i / missing.length, 0);
        try {
          await downloadModel(key, (ratio) => {
            const overall = (i + ratio) / missing.length;
            opts?.onProgress?.(spec.label, overall, Math.round(ratio * 100));
          });
          invalidateNeuralSession(key);
          downloaded.push(key);
        } catch (err) {
          console.warn(`Auto-tune failed to download ${spec.label}:`, err);
          failed.push(key);
        }
      }

      current = await listModelStatuses();
      setModelStatuses(current);
      if (downloaded.length > 0) setModelRefreshSignal((n) => n + 1);
      return { statuses: current, downloaded, failed, cancelled: false };
    },
    []
  );

  const ensureDiagnostics = useCallback((): DiagnosticsResult | null => {
    if (!origImageData) return null;
    if (diagnostics && Object.keys(diagnostics.semantic_breakdown || {}).length > 0) {
      return diagnostics;
    }
    const { rgb } = imageDataToRGB(origImageData);
    const breakdown = extractSemanticBreakdown(rgb);
    const activeDiag = diagnoseImage(rgb, breakdown);
    setDiagnostics(activeDiag);
    return activeDiag;
  }, [origImageData, diagnostics]);

  const applyDiagnosticsToConfig = useCallback(
    (
      activeDiag: DiagnosticsResult,
      baseCfg: PipelineConfig,
      statuses: Record<ModelKey, ModelStatus>,
      options?: { respectExplicitMode?: boolean }
    ) => {
      const mergedCfg: PipelineConfig = {
        ...baseCfg,
        ...activeDiag.recommended_parameters,
        enable_diagnostics: true,
        auto_tune: false,
        enable_zero_dce:
          Boolean(statuses.zerodce?.cached) && Boolean(activeDiag.recommended_parameters.enable_zero_dce),
        eye_clarity: statuses.yunet?.cached
          ? (activeDiag.recommended_parameters.eye_clarity ?? baseCfg.eye_clarity)
          : 1.0,
      };
      const targetStyle: StyleProfile =
        activeDiag.style_confidence >= AUTO_STYLE_CONFIDENCE ? activeDiag.suggested_style : 'photo';
      let hasMatchingSr = false;
      if (targetStyle === 'manga') {
        const cachedManga =
          mergedCfg.scale > 2.0 && statuses.manga4x?.cached
            ? 'mangajanai4x'
            : mergedCfg.scale <= 2.0 && statuses.manga?.cached
              ? 'mangajanai2x'
              : findFirstCachedMangaModel(statuses);
        if (cachedManga) {
          mergedCfg.sr_style = 'manga';
          mergedCfg.manga_sr_model = cachedManga;
          hasMatchingSr = true;
        }
      } else if (targetStyle === 'anime') {
        const cachedAnime =
          mergedCfg.scale <= 2.0 && statuses.animesharp2x?.cached
            ? 'animesharp2x'
            : findFirstCachedAnimeModel(statuses);
        if (cachedAnime) {
          mergedCfg.sr_style = 'anime';
          mergedCfg.anime_sr_model = cachedAnime;
          hasMatchingSr = true;
        }
      } else {
        const cachedPhoto =
          mergedCfg.scale <= 2.0 && statuses.span2x?.cached
            ? 'span2x'
            : mergedCfg.scale > 2.0 && statuses.span?.cached
              ? 'span'
              : findFirstCachedPhotoModel(statuses);
        if (cachedPhoto) {
          mergedCfg.sr_style = 'photo';
          mergedCfg.photo_sr_model = cachedPhoto;
          hasMatchingSr = true;
        }
      }

      if (
        !options?.respectExplicitMode &&
        mergedCfg.scale > 1.01 &&
        hasMatchingSr &&
        mergedCfg.mode === ProcessingMode.PURE_DSP
      ) {
        mergedCfg.mode = ProcessingMode.HYBRID;
      }

      const nextCfg = reconcileConfigWithModels(mergedCfg, statuses);
      const styleName =
        activeDiag.suggested_style.charAt(0).toUpperCase() + activeDiag.suggested_style.slice(1);
      const confPct = Math.round(activeDiag.style_confidence * 100);
      return { activeDiag, nextCfg, styleName, confPct };
    },
    []
  );

  const handleApplyAutoTune = useCallback(async () => {
    if (!origImageData || isProcessing) return;
    const activeDiag = ensureDiagnostics();
    if (!activeDiag) return;

    const currentStatuses = modelStatuses ?? (await listModelStatuses());
    const needed = planAutoTuneDownloads(activeDiag, config, currentStatuses);
    let finalStatuses = currentStatuses;
    let dlNote = '';

    if (needed.length > 0) {
      cancelRef.current = false;
      setIsProcessing(true);
      setProgress(0.02);
      try {
        const dl = await ensureAutoTuneModels(needed, {
          onProgress: (label, ratio, pct) => {
            setProgress(ratio);
            setStatusText(`Auto-tune: downloading ${label} (${pct}%)…`);
          },
          shouldCancel: () => cancelRef.current,
        });
        finalStatuses = dl.statuses;
        if (dl.cancelled) {
          setStatusText('Auto-tune download cancelled.');
          setProgress(0);
          return;
        }
        if (dl.downloaded.length > 0) {
          dlNote = ` · downloaded ${dl.downloaded.map((k) => MODEL_REGISTRY[k].label).join(', ')}`;
        }
        if (dl.failed.length > 0) {
          dlNote += ` · unavailable: ${dl.failed.map((k) => MODEL_REGISTRY[k].label).join(', ')}`;
        }
      } finally {
        setIsProcessing(false);
        cancelRef.current = false;
        setProgress(0);
      }
    }

    const built = applyDiagnosticsToConfig(activeDiag, config, finalStatuses);
    explicitFieldsRef.current = new Set();
    setConfig(built.nextCfg);
    setPresetLabel(`Auto · ${built.styleName}`);
    setStatusText(
      built.activeDiag.explanations?.[0]
        ? `Applied auto-tune (${built.styleName} · ${built.confPct}%)${dlNote}: ${built.activeDiag.explanations[0]}`
        : `Applied auto-tune parameters for ${built.styleName} (${built.confPct}%)${dlNote}.`
    );
  }, [
    origImageData,
    isProcessing,
    ensureDiagnostics,
    modelStatuses,
    config,
    ensureAutoTuneModels,
    applyDiagnosticsToConfig,
  ]);

  const handleAutoEnhance = useCallback(async () => {
    if (!origImageData || isProcessing) return;
    const activeDiag = ensureDiagnostics();
    if (!activeDiag) return;

    cancelRef.current = false;
    setIsProcessing(true);
    setProgress(0.02);

    let finalStatuses = modelStatuses ?? (await listModelStatuses());
    const needed = planAutoTuneDownloads(activeDiag, config, finalStatuses);
    let failedLabels: string[] = [];
    let handedOffToPipeline = false;

    try {
      if (needed.length > 0) {
        const dl = await ensureAutoTuneModels(needed, {
          onProgress: (label, ratio, pct) => {
            setProgress(0.02 + ratio * 0.23);
            setStatusText(`Auto-tune: downloading ${label} (${pct}%)…`);
          },
          shouldCancel: () => cancelRef.current,
        });
        finalStatuses = dl.statuses;
        if (dl.cancelled) {
          setProgress(0);
          setStatusText('Auto-enhance cancelled.');
          return;
        }
        if (dl.failed.length > 0) {
          failedLabels = dl.failed.map((k) => MODEL_REGISTRY[k].label);
        }
      }

      const built = applyDiagnosticsToConfig(activeDiag, config, finalStatuses);
      explicitFieldsRef.current = new Set();
      setConfig(built.nextCfg);
      setPresetLabel(`Auto · ${built.styleName}`);
      setStatusText(
        failedLabels.length > 0
          ? `Auto (${built.styleName} · ${built.confPct}%) — skipped unavailable: ${failedLabels.join(', ')}`
          : built.activeDiag.explanations?.[0]
            ? `Auto (${built.styleName} · ${built.confPct}%): ${built.activeDiag.explanations[0]}`
            : `Auto-tuned for ${built.styleName} (${built.confPct}%)…`
      );
      handedOffToPipeline = true;
      const base = needed.length > 0 ? 0.25 : 0;
      await executeEnhancement(built.nextCfg, {
        statusesOverride: finalStatuses,
        skipLockCheck: true,
        progressBase: base,
        progressSpan: 1 - base,
      });
    } catch (err) {
      if (!handedOffToPipeline) {
        const msg = err instanceof Error ? err.message : String(err);
        setStatusText(`Error: ${msg}`);
        setProgress(0);
        showHelp('Auto-enhance error', msg);
      }
    } finally {
      if (!handedOffToPipeline) {
        setIsProcessing(false);
        cancelRef.current = false;
      }
    }
  }, [
    origImageData,
    isProcessing,
    ensureDiagnostics,
    modelStatuses,
    config,
    ensureAutoTuneModels,
    applyDiagnosticsToConfig,
    executeEnhancement,
  ]);

  const handleEnhance = useCallback(() => {
    void executeEnhancement(config);
  }, [config, executeEnhancement]);

  const handlePresetChange = useCallback(
    (label: string) => {
      const key = label.toLowerCase();
      const rawNext = getPresetConfig(key, config);
      if (!rawNext) return;
      const next = modelStatuses ? reconcileConfigWithModels(rawNext, modelStatuses) : rawNext;
      explicitFieldsRef.current = new Set();
      setPresetLabel(label);
      setConfig(next);
      const summary = PRESET_SUMMARIES[key];
      if (summary) setStatusText(`${label}: ${summary}`);
    },
    [config, modelStatuses]
  );

  const handleReset = useCallback(() => {
    const rawDef = createDefaultConfig();
    rawDef.mode = config.mode;
    const def = modelStatuses ? reconcileConfigWithModels(rawDef, modelStatuses) : rawDef;
    explicitFieldsRef.current = new Set();
    setPresetLabel('Balanced');
    setConfig(def);
    setStatusText('Parameters reset to defaults.');
  }, [config.mode, modelStatuses]);

  const handleSave = useCallback(() => {
    const target = enhCanvas || origCanvas;
    if (!target) return;
    const fmt = config.output_format;
    const mime = fmt === 'JPEG' ? 'image/jpeg' : fmt === 'WebP' ? 'image/webp' : 'image/png';
    const ext = fmt === 'JPEG' ? 'jpg' : fmt.toLowerCase();
    const quality = fmt === 'PNG' ? undefined : 0.95;

    target.toBlob(
      (blob) => {
        if (!blob) return;
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `${fileName}${FORCED_OUTPUT_SUFFIX}.${ext}`;
        a.click();
        revokeObjectUrlSoon(url);
        setStatusText(`Saved ${fileName}${FORCED_OUTPUT_SUFFIX}.${ext} (${target.width} × ${target.height})`);
      },
      mime,
      quality
    );
  }, [enhCanvas, origCanvas, config.output_format, fileName, revokeObjectUrlSoon]);

  const drainThumbQueue = useCallback(async () => {
    if (thumbWorkerRunningRef.current) return;
    thumbWorkerRunningRef.current = true;
    try {
      while (mountedRef.current && thumbQueueRef.current.length > 0) {
        const next = thumbQueueRef.current.shift();
        if (!next) break;
        if (next.epoch !== batchEpochRef.current) continue;
        const current = batchItemsRef.current.find((it) => it.id === next.id);
        if (!current) continue;
        const compactUrl = await createCompactThumbUrl(next.file, 320);
        if (!compactUrl) continue;
        const stillExists =
          mountedRef.current &&
          next.epoch === batchEpochRef.current &&
          batchItemsRef.current.find((it) => it.id === next.id);
        if (!stillExists) {
          URL.revokeObjectURL(compactUrl);
          continue;
        }
        const replacedUrl = stillExists.thumbUrl;
        setBatchItems((prev) => prev.map((it) => (it.id === next.id ? { ...it, thumbUrl: compactUrl } : it)));
        revokeObjectUrlSoon(replacedUrl, 1200);
      }
    } finally {
      thumbWorkerRunningRef.current = false;
    }
  }, [revokeObjectUrlSoon]);

  const handleBatchAddFiles = useCallback(
    (files: FileList | File[]) => {
      const incoming = Array.from(files).filter(
        (f) => f.type.startsWith('image/') || /\.(png|jpe?g|webp|bmp|gif|avif|jfif)$/i.test(f.name)
      );
      if (incoming.length === 0) {
        setStatusText('No supported image files found.');
        return;
      }
      const epoch = batchEpochRef.current;
      const created: BatchItem[] = incoming.map((file, i) => ({
        id: `${Date.now()}_${i}_${Math.random().toString(36).slice(2, 8)}`,
        file,
        baseName: file.name.replace(/\.[^.]+$/, '') || `image_${i + 1}`,
        thumbUrl: URL.createObjectURL(file),
        status: 'queued',
        progress: 0,
      }));
      setBatchItems((prev) => [...prev, ...created]);
      for (const item of created) {
        thumbQueueRef.current.push({ id: item.id, file: item.file, epoch });
      }
      void drainThumbQueue();
      setStatusText(`Added ${created.length} image${created.length === 1 ? '' : 's'} to batch queue.`);
    },
    [drainThumbQueue]
  );

  const handleBatchRemoveItem = useCallback(
    (id: string) => {
      const target = batchItemsRef.current.find((it) => it.id === id);
      if (target) revokeObjectUrlSoon(target.thumbUrl, 0);
      thumbQueueRef.current = thumbQueueRef.current.filter((q) => q.id !== id);
      setBatchItems((prev) => prev.filter((it) => it.id !== id));
      setBatchPreviewId((prev) => {
        if (prev === id) ++previewGenRef.current;
        return prev === id ? null : prev;
      });
    },
    [revokeObjectUrlSoon]
  );

  const handleBatchClearAll = useCallback(() => {
    ++batchEpochRef.current;
    ++previewGenRef.current;
    thumbQueueRef.current.length = 0;
    for (const it of batchItemsRef.current) URL.revokeObjectURL(it.thumbUrl);
    setBatchItems([]);
    setBatchPreviewId(null);
    setProgress(0);
    setStatusText('Batch queue cleared.');
  }, []);

  const handleBatchClearDone = useCallback(() => {
    let clearedPreview = false;
    const doneIds = new Set<string>();
    for (const it of batchItemsRef.current) {
      if (it.status === 'done') {
        doneIds.add(it.id);
        if (it.id === batchPreviewId) clearedPreview = true;
        URL.revokeObjectURL(it.thumbUrl);
      }
    }
    if (doneIds.size === 0) return;
    thumbQueueRef.current = thumbQueueRef.current.filter((q) => !doneIds.has(q.id));
    setBatchItems((prev) => prev.filter((it) => !doneIds.has(it.id)));
    if (clearedPreview) {
      ++previewGenRef.current;
      setBatchPreviewId(null);
    }
  }, [batchPreviewId]);

  const handleBatchCancel = useCallback(() => {
    cancelRef.current = true;
    batchCancelRef.current = true;
    abortActiveNeuralWork();
    setStatusText('Cancelling batch…');
  }, []);

  const handleBatchRun = useCallback(async () => {
    const snapshot = batchItemsRef.current;
    if (isProcessing || isBatchRunning || snapshot.length === 0) return;

    ++previewGenRef.current;
    setBatchPreviewId(null);

    const pendingIds = snapshot
      .filter((it) => it.status === 'queued' || it.status === 'cancelled' || it.status === 'error')
      .map((it) => it.id);
    const targetIds = pendingIds.length > 0 ? pendingIds : snapshot.map((it) => it.id);

    if (pendingIds.length === 0) {
      setBatchItems((prev) =>
        prev.map((it) => ({
          ...it,
          status: 'queued',
          progress: 0,
          stage: undefined,
          error: undefined,
          outBlob: undefined,
          outW: undefined,
          outH: undefined,
          latencyMs: undefined,
          styleTag: undefined,
        }))
      );
    }

    cancelRef.current = false;
    batchCancelRef.current = false;
    setIsProcessing(true);
    setIsBatchRunning(true);

    const queueTotal = Math.max(1, snapshot.length);
    const priorDoneCount = pendingIds.length === 0 ? 0 : snapshot.filter((it) => it.status === 'done').length;
    setProgress(priorDoneCount / queueTotal);

    let doneCount = 0;
    let errorCount = 0;
    let firstError = '';
    let cancelled = false;
    let liveStatuses: Record<ModelKey, ModelStatus> = modelStatuses ?? (await listModelStatuses());
    const total = targetIds.length;

    try {
      for (let i = 0; i < total; i++) {
        if (batchCancelRef.current) {
          cancelled = true;
          break;
        }
        const id = targetIds[i];
        const currentItem = batchItemsRef.current.find((it) => it.id === id);
        if (!currentItem) continue;

        setBatchItems((prev) =>
          prev.map((it) =>
            it.id === id
              ? { ...it, status: 'processing', progress: 0.03, stage: 'Decoding…', error: undefined }
              : it
          )
        );
        setProgress((priorDoneCount + i + 0.03) / queueTotal);
        setStatusText(`Batch ${i + 1}/${total} · decoding ${currentItem.file.name}…`);

        let srcCanvas: HTMLCanvasElement | null = null;
        let outCanvas: HTMLCanvasElement | null = null;
        try {
          srcCanvas = await decodeBlobToCanvas(currentItem.file);
          const ctx = srcCanvas.getContext('2d');
          if (!ctx) throw new Error('Unable to read canvas context');
          let imgData: ImageData | null = ctx.getImageData(0, 0, srcCanvas.width, srcCanvas.height);
          const origW = srcCanvas.width;
          const origH = srcCanvas.height;
          srcCanvas.width = 0;
          srcCanvas.height = 0;
          srcCanvas = null;

          let runCfg: PipelineConfig = {
            ...config,
            enable_zero_dce: Boolean(liveStatuses.zerodce?.cached) && config.enable_zero_dce,
            eye_clarity: liveStatuses.yunet?.cached ? config.eye_clarity : 1.0,
          };
          let styleTag: string | undefined;

          let precomputed:
            | {
                rgb: RGBBuffer;
                alpha: Uint8ClampedArray;
                isGrayscale: boolean;
                diag: DiagnosticsResult;
                semMasks?: SemanticMasks;
              }
            | undefined;

          if (batchAutoTune) {
            setBatchItems((prev) =>
              prev.map((it) => (it.id === id ? { ...it, origW, origH, stage: 'Diagnosing…', progress: 0.08 } : it))
            );
            const { rgb, alpha, isGrayscale } = imageDataToRGB(imgData);
            const semMasks = extractSemanticMasks(rgb);
            const diag = diagnoseImage(rgb, semMasks.breakdown);
            precomputed = { rgb, alpha, isGrayscale, diag, semMasks };

            const needed = planAutoTuneDownloads(diag, runCfg, liveStatuses, {
              respectExplicitMode: true,
            });
            if (needed.length > 0) {
              const dl = await ensureAutoTuneModels(needed, {
                onProgress: (label, ratio, pct) => {
                  const stage = `Downloading ${label} (${pct}%)…`;
                  const itemFrac = 0.08 + ratio * 0.1;
                  setProgress((priorDoneCount + i + itemFrac) / queueTotal);
                  setStatusText(`Batch ${i + 1}/${total} · ${stage}`);
                  setBatchItems((prev) =>
                    prev.map((it) => (it.id === id ? { ...it, origW, origH, stage, progress: itemFrac } : it))
                  );
                },
                shouldCancel: () => cancelRef.current || batchCancelRef.current,
              });
              liveStatuses = dl.statuses;
              if (dl.cancelled) {
                throw new PipelineCancelledError('Batch cancelled during model download');
              }
            }

            const built = applyDiagnosticsToConfig(diag, config, liveStatuses, {
              respectExplicitMode: true,
            });
            runCfg = built.nextCfg;
            styleTag = built.styleName;
          } else {
            const manualSr = planManualSrDownload(runCfg, liveStatuses, explicitFieldsRef.current);
            if (manualSr.keys.length > 0) {
              const dl = await ensureAutoTuneModels(manualSr.keys, {
                onProgress: (label, ratio, pct) => {
                  const stage = `Downloading ${label} (${pct}%)…`;
                  const itemFrac = 0.06 + ratio * 0.1;
                  setProgress((priorDoneCount + i + itemFrac) / queueTotal);
                  setStatusText(`Batch ${i + 1}/${total} · ${stage}`);
                  setBatchItems((prev) =>
                    prev.map((it) => (it.id === id ? { ...it, origW, origH, stage, progress: itemFrac } : it))
                  );
                },
                shouldCancel: () => cancelRef.current || batchCancelRef.current,
              });
              liveStatuses = dl.statuses;
              if (dl.cancelled) {
                throw new PipelineCancelledError('Batch cancelled during model download');
              }
            }
            if (Object.keys(manualSr.patch).length > 0) {
              runCfg = { ...runCfg, ...manualSr.patch };
            }
          }

          const safeConfig = reconcileConfigWithModels(runCfg, liveStatuses);

          const res = await runPureScalePipeline(imgData, safeConfig, {
            progress: (stage, ratio) => {
              const itemFrac = ratio * 0.94;
              setProgress((priorDoneCount + i + itemFrac) / queueTotal);
              setStatusText(`Batch ${i + 1}/${total} · ${currentItem.file.name} · ${stage}`);
              setBatchItems((prev) =>
                prev.map((it) => (it.id === id ? { ...it, origW, origH, progress: itemFrac, stage } : it))
              );
            },
            shouldCancel: () => cancelRef.current || batchCancelRef.current,
            explicitFields: batchAutoTune ? new Set() : explicitFieldsRef.current,
            precomputed,
          });
          precomputed = undefined;
          imgData = null;

          outCanvas = imageDataToCanvas(res.imageData);
          const outW = outCanvas.width;
          const outH = outCanvas.height;
          const latencyMs = res.latency_ms;
          const backendName = res.neural_fallback_used ? 'PureDSP' : res.backend_name;

          setBatchItems((prev) =>
            prev.map((it) => (it.id === id ? { ...it, stage: 'Encoding…', progress: 0.96 } : it))
          );
          setProgress((priorDoneCount + i + 0.96) / queueTotal);
          const { blob, ext } = await canvasToBlob(outCanvas, config.output_format);
          outCanvas.width = 0;
          outCanvas.height = 0;
          outCanvas = null;

          doneCount++;
          setProgress((priorDoneCount + i + 1) / queueTotal);
          setBatchItems((prev) =>
            prev.map((it) =>
              it.id === id
                ? {
                    ...it,
                    status: 'done',
                    progress: 1,
                    stage: undefined,
                    origW,
                    origH,
                    outW,
                    outH,
                    outBlob: blob,
                    outExt: ext,
                    outFileName: `${it.baseName}${FORCED_OUTPUT_SUFFIX}.${ext}`,
                    latencyMs,
                    styleTag,
                    backendName,
                  }
                : it
            )
          );
        } catch (err) {
          if (srcCanvas) {
            srcCanvas.width = 0;
            srcCanvas.height = 0;
          }
          if (outCanvas) {
            outCanvas.width = 0;
            outCanvas.height = 0;
          }
          if (err instanceof PipelineCancelledError || batchCancelRef.current) {
            cancelled = true;
            setBatchItems((prev) =>
              prev.map((it) => (it.id === id ? { ...it, status: 'cancelled', progress: 0, stage: undefined } : it))
            );
            break;
          }
          errorCount++;
          const msg = err instanceof Error ? err.message : String(err);
          if (!firstError) firstError = msg;
          setBatchItems((prev) =>
            prev.map((it) => (it.id === id ? { ...it, status: 'error', progress: 0, stage: undefined, error: msg } : it))
          );
        }
      }

      if (cancelled) {
        setStatusText(`Batch stopped · ${doneCount}/${total} completed.`);
        setProgress(0);
      } else if (errorCount > 0) {
        setStatusText(
          `Batch complete · ${doneCount} done, ${errorCount} failed${firstError ? ` — ${firstError}` : ''}`
        );
        if (doneCount === 0) {
          setProgress(0);
          showHelp(
            'Batch failed',
            `All ${errorCount} image${errorCount === 1 ? '' : 's'} failed to process.\n\nReason: ${firstError || 'Unknown error'}`
          );
        } else {
          setProgress(1);
        }
      } else {
        setStatusText(`Batch complete · ${doneCount} done.`);
        setProgress(1);
      }
      setModelRefreshSignal((n) => n + 1);
    } finally {
      setIsBatchRunning(false);
      setIsProcessing(false);
      cancelRef.current = false;
      batchCancelRef.current = false;
    }
  }, [
    isProcessing,
    isBatchRunning,
    batchAutoTune,
    config,
    modelStatuses,
    ensureAutoTuneModels,
    applyDiagnosticsToConfig,
    showHelp,
  ]);

  const handleBatchDownloadItem = useCallback(
    (item: BatchItem) => {
      if (!item.outBlob) return;
      const url = URL.createObjectURL(item.outBlob);
      const a = document.createElement('a');
      a.href = url;
      a.download = item.outFileName || `${item.baseName}${FORCED_OUTPUT_SUFFIX}.${item.outExt || 'png'}`;
      a.click();
      revokeObjectUrlSoon(url);
      setStatusText(`Saved ${a.download} (${formatBytes(item.outBlob.size)})`);
    },
    [revokeObjectUrlSoon]
  );

  const handleBatchDownloadZip = useCallback(async () => {
    const done = batchItemsRef.current.filter((it) => it.status === 'done' && it.outBlob);
    if (done.length === 0 || isZipping || isBatchRunning) return;
    setIsZipping(true);
    setZipProgress(0.04);
    setStatusText(`Packing ${done.length} image${done.length === 1 ? '' : 's'} into ZIP…`);
    try {
      const zip = new JSZip();
      const usedNames = new Set<string>();
      for (const item of done) {
        if (!item.outBlob) continue;
        const rawName = item.outFileName || `${item.baseName}${FORCED_OUTPUT_SUFFIX}.${item.outExt || 'png'}`;
        const uniqueName = dedupeFileName(rawName, usedNames);
        zip.file(uniqueName, item.outBlob);
      }
      const archive = await zip.generateAsync(
        { type: 'blob', compression: 'STORE' },
        (meta) => setZipProgress(Math.max(0.04, Math.min(1, meta.percent / 100)))
      );
      const url = URL.createObjectURL(archive);
      const a = document.createElement('a');
      a.href = url;
      a.download = `purescale_batch_${done.length}.zip`;
      a.click();
      revokeObjectUrlSoon(url);
      setStatusText(`Downloaded ${a.download} (${formatBytes(archive.size)}).`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setStatusText(`ZIP export failed: ${msg}`);
      showHelp('ZIP export failed', msg);
    } finally {
      setIsZipping(false);
      setZipProgress(0);
    }
  }, [isZipping, isBatchRunning, showHelp, revokeObjectUrlSoon]);

  const handleBatchPreviewItem = useCallback(
    async (item: BatchItem) => {
      if (!item.outBlob) return;
      const pGen = ++previewGenRef.current;
      setStatusText(`Opening preview for ${item.file.name}…`);
      let oCanvas: HTMLCanvasElement | null = null;
      let eCanvas: HTMLCanvasElement | null = null;
      try {
        [oCanvas, eCanvas] = await Promise.all([
          decodeBlobToCanvas(item.file),
          decodeBlobToCanvas(item.outBlob),
        ]);
        if (
          !mountedRef.current ||
          previewGenRef.current !== pGen ||
          !batchItemsRef.current.some((it) => it.id === item.id)
        ) {
          releaseCanvas(oCanvas);
          releaseCanvas(eCanvas);
          return;
        }
        const oCtx = oCanvas.getContext('2d');
        if (!oCtx) throw new Error('Unable to read preview image');
        const oData = oCtx.getImageData(0, 0, oCanvas.width, oCanvas.height);

        setBatchPreviewId(item.id);
        setOrigCanvas(oCanvas);
        setOrigImageData(oData);
        setEnhCanvas(eCanvas);
        setFileName(item.baseName);
        setSplitPos(0.5);
        setViewMode('split');
        setStatusText(
          `Previewing ${item.file.name} · ${oCanvas.width}×${oCanvas.height} → ${eCanvas.width}×${eCanvas.height}`
        );

        const gen = ++diagGenRef.current;
        clearDiagTimer();
        diagTimerRef.current = window.setTimeout(() => {
          diagTimerRef.current = null;
          if (!mountedRef.current || diagGenRef.current !== gen) return;
          try {
            const { rgb } = imageDataToRGB(oData);
            const breakdown = extractSemanticBreakdown(rgb);
            setDiagnostics(diagnoseImage(rgb, breakdown));
          } catch {
            // ignore preview diagnostics failure
          }
        }, 20);
      } catch (err) {
        releaseCanvas(oCanvas);
        releaseCanvas(eCanvas);
        if (!mountedRef.current || previewGenRef.current !== pGen) return;
        const msg = err instanceof Error ? err.message : String(err);
        setStatusText(`Preview failed: ${msg}`);
      }
    },
    [clearDiagTimer]
  );

  const isBatchTab = activeTab === 'Batch';

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && helpModal) {
        e.preventDefault();
        setHelpModal(null);
        return;
      }
      if (e.key === 'Escape' && isFullscreen) {
        e.preventDefault();
        setIsFullscreen(false);
        return;
      }
      if (isProcessing || presetOpen || helpModal) return;
      const tag = (document.activeElement?.tagName || '').toLowerCase();
      if (tag === 'input' || tag === 'textarea') return;

      const ctrl = e.ctrlKey || e.metaKey;
      const key = e.key.toLowerCase();
      if (ctrl && key === 'o') {
        if (isBatchTab) return;
        e.preventDefault();
        openFileDialog();
      } else if (ctrl && key === 's') {
        if (isBatchTab) return;
        e.preventDefault();
        handleSave();
      } else if (ctrl && key === 'e') {
        e.preventDefault();
        handleEnhance();
      } else if (ctrl && key === 'a') {
        e.preventDefault();
        handleAutoEnhance();
      } else if (ctrl && key === 'r') {
        e.preventDefault();
        handleReset();
      } else if (!ctrl && e.code === 'Space') {
        if (!origCanvas || !enhCanvas) return;
        e.preventDefault();
        const order: ViewMode[] = ['original', 'enhanced', 'split'];
        const idx = order.indexOf(viewMode);
        setViewMode(order[(idx + 1) % order.length]);
      } else if (!ctrl && key === 'f') {
        canvasRef.current?.fitToWindow();
      } else if (!ctrl && key === 'v') {
        if (!origCanvas) return;
        e.preventDefault();
        setIsFullscreen((v) => !v);
      } else if (!ctrl && key === '1') {
        canvasRef.current?.zoom100();
      } else if (!ctrl && (e.key === '+' || e.key === '=')) {
        canvasRef.current?.zoomStep(1.15);
      } else if (!ctrl && (e.key === '-' || e.key === '_')) {
        canvasRef.current?.zoomStep(0.85);
      } else if (!ctrl && (e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
        if (!origCanvas || !enhCanvas || viewMode !== 'split') return;
        e.preventDefault();
        const step = e.shiftKey ? 0.1 : 0.02;
        const delta = e.key === 'ArrowLeft' ? -step : step;
        setSplitPos((p) => Math.max(0, Math.min(1, p + delta)));
      } else if (!ctrl && key === 'r') {
        handleReset();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    isProcessing,
    presetOpen,
    helpModal,
    isFullscreen,
    isBatchTab,
    viewMode,
    origCanvas,
    enhCanvas,
    openFileDialog,
    handleSave,
    handleEnhance,
    handleAutoEnhance,
    handleReset,
  ]);

  useEffect(() => {
    if (!origCanvas) return;
    const id = window.requestAnimationFrame(() => {
      canvasRef.current?.fitToWindow();
    });
    return () => window.cancelAnimationFrame(id);
  }, [isFullscreen, origCanvas]);

  const handleTabChange = (tab: SidebarTab) => {
    setActiveTab(tab);
    setInspectorScrolled(false);
    if (inspectorScrollRef.current) inspectorScrollRef.current.scrollTop = 0;
  };

  const splitPct = Math.round(splitPos * 100);
  const showBatchStage = isBatchTab && !batchPreviewId;
  const isBatchEmptyStage = showBatchStage;
  const batchDoneCount = batchItems.filter((it) => it.status === 'done' && it.outBlob).length;
  const batchPendingCount = batchItems.filter(
    (it) => it.status === 'queued' || it.status === 'cancelled' || it.status === 'error'
  ).length;
  const batchPrimaryLabel =
    batchPendingCount === 0
      ? 'Re-run'
      : batchPendingCount < batchItems.length
        ? `Enhance ${batchPendingCount}`
        : 'Enhance all';
  const batchZipLabel = isZipping
    ? 'Zipping…'
    : batchDoneCount > 0 && batchDoneCount < batchItems.length
      ? `ZIP (${batchDoneCount})`
      : 'ZIP';
  const liveBatchOverallProgress =
    batchItems.length === 0
      ? 0
      : batchItems.reduce(
          (sum, it) =>
            sum +
            (it.status === 'done'
              ? 1
              : it.status === 'processing'
                ? Math.max(0, Math.min(0.99, it.progress))
                : 0),
          0
        ) / batchItems.length;
  const activeFooterRatio =
    inlineDlKey !== null
      ? inlineDlPct / 100
      : cardDlRatio !== null
        ? cardDlRatio
        : isZipping
          ? zipProgress
          : isBatchRunning
            ? liveBatchOverallProgress
            : progress;
  const showFooterProgress =
    inlineDlKey !== null ||
    cardDlRatio !== null ||
    isZipping ||
    (isProcessing && !(isBatchTab && isBatchRunning));
  const footerProgressPct = Math.round(Math.max(0, Math.min(1, activeFooterRatio)) * 100);

  return (
    <div className="m3-app">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/*"
        className="m3-visually-hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) loadFile(f);
          e.target.value = '';
        }}
      />

      {/* Top bar */}
      <header className="m3-topbar">
        <div className="m3-brand">
          <div className="m3-brand-mark" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
              <path d="M8 10.5H5.5A1.5 1.5 0 0 0 4 12v6.5A1.5 1.5 0 0 0 5.5 20H12a1.5 1.5 0 0 0 1.5-1.5V16" opacity="0.65" />
              <rect x="8.5" y="4" width="11.5" height="11.5" rx="3" />
              <path
                className="m3-brand-star"
                d="M14.25 7.1l.8 1.85 1.85.8-1.85.8-.8 1.85-.8-1.85-1.85-.8 1.85-.8.8-1.85z"
                fill="currentColor"
                stroke="none"
              />
            </svg>
          </div>
          <span className="m3-brand-title">PureScale</span>
        </div>

        <div className="m3-topbar-meta">
          {!showBatchStage && origCanvas && (
            <>
              <span className="m3-topbar-file" title={fileName}>
                {fileName}
              </span>
              <span aria-hidden="true">·</span>
              <span>
                {origCanvas.width} × {origCanvas.height}
              </span>
              {enhCanvas ? (
                <>
                  <span aria-hidden="true">→</span>
                  <strong>
                    {enhCanvas.width} × {enhCanvas.height}
                  </strong>
                  <span aria-hidden="true">·</span>
                  <span>{(enhCanvas.width / Math.max(1, origCanvas.width)).toFixed(1)}×</span>
                </>
              ) : (
                <>
                  <span aria-hidden="true">·</span>
                  <span>Target {config.scale.toFixed(1)}×</span>
                </>
              )}
            </>
          )}
        </div>

        <div className="m3-topbar-actions">
          <a
            className="m3-icon-btn m3-github-btn"
            href="https://github.com/Barybht/purescale-web"
            target="_blank"
            rel="noopener noreferrer"
            aria-label="GitHub repository"
            title="GitHub repository"
          >
            <svg width="19" height="19" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
              <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0 1 12 6.844a9.59 9.59 0 0 1 2.504.337c1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.02 10.02 0 0 0 22 12.017C22 6.484 17.522 2 12 2z" />
            </svg>
          </a>

          <button
            type="button"
            className="m3-icon-btn m3-theme-btn"
            aria-label={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            title={theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'}
            onClick={() => setTheme((prev) => (prev === 'dark' ? 'light' : 'dark'))}
          >
            {theme === 'dark' ? (
              <svg key="sun" className="m3-theme-icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <circle cx="12" cy="12" r="4" />
                <path d="M12 2v2" />
                <path d="M12 20v2" />
                <path d="M4.93 4.93l1.41 1.41" />
                <path d="M17.66 17.66l1.41 1.41" />
                <path d="M2 12h2" />
                <path d="M20 12h2" />
                <path d="M6.34 17.66l-1.41 1.41" />
                <path d="M19.07 4.93l-1.41 1.41" />
              </svg>
            ) : (
              <svg key="moon" className="m3-theme-icon" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
              </svg>
            )}
          </button>

          {!isBatchTab && origCanvas && (
            <>
              <button
                type="button"
                className="m3-btn m3-btn-sm m3-btn-tonal m3-btn-open"
                disabled={isProcessing}
                onClick={openFileDialog}
              >
                <svg className="m3-btn-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="17 8 12 3 7 8" />
                  <line x1="12" y1="3" x2="12" y2="15" />
                </svg>
                Open
              </button>

              <button
                type="button"
                className="m3-btn m3-btn-sm m3-btn-filled m3-btn-save"
                disabled={isProcessing}
                onClick={handleSave}
              >
                <svg className="m3-btn-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                  <polyline points="7 10 12 15 17 10" />
                  <line x1="12" y1="15" x2="12" y2="3" />
                </svg>
                Save
              </button>
            </>
          )}
        </div>
      </header>

      {/* Main Workspace */}
      <div className={`m3-workspace${isBatchEmptyStage ? ' m3-workspace--batch-empty' : ''}`}>
        {/* Navigation rail */}
        <nav className="m3-rail" aria-label="Enhancement tools">
          {SIDEBAR_TABS.map((tab) => {
            const active = activeTab === tab;
            return (
              <button
                key={tab}
                type="button"
                className={`m3-rail-item${active ? ' active' : ''}`}
                aria-current={active ? 'page' : undefined}
                onClick={() => handleTabChange(tab)}
              >
                <span className="m3-rail-pill">
                  <span className="m3-rail-icon">
                    <TabIcon tab={tab} />
                  </span>
                  {tab === 'Batch' && batchItems.length > 0 && (
                    <span className="m3-rail-badge" aria-label={`${batchItems.length} queued`}>
                      {batchItems.length > 99 ? '99+' : batchItems.length}
                    </span>
                  )}
                </span>
                <span className="m3-rail-label">{tab}</span>
              </button>
            );
          })}
          <div className="m3-rail-spacer" />
          <button
            type="button"
            className="m3-icon-btn m3-rail-shortcuts"
            aria-label="Keyboard shortcuts"
            title="Keyboard shortcuts"
            onClick={() => showHelp('Keyboard shortcuts', SHORTCUTS_HELP)}
          >
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <rect x="2" y="4" width="20" height="16" rx="3" />
              <path d="M6 8h.01" />
              <path d="M10 8h.01" />
              <path d="M14 8h.01" />
              <path d="M18 8h.01" />
              <path d="M8 12h.01" />
              <path d="M12 12h.01" />
              <path d="M16 12h.01" />
              <path d="M7 16h10" />
            </svg>
          </button>
        </nav>

        {/* Inspector panel */}
        <aside className={`m3-inspector${mobileSheetOpen ? ' expanded' : ''}`}>
          <div className={`m3-inspector-actions${inspectorScrolled ? ' scrolled' : ''}`}>
            {isProcessing ? (
              <div className="m3-inspector-actions-row">
                <button
                  type="button"
                  className="m3-btn m3-btn-error m3-action-primary"
                  onClick={() => {
                    if (isBatchRunning) {
                      handleBatchCancel();
                      return;
                    }
                    cancelRef.current = true;
                    abortActiveNeuralWork();
                    setStatusText('Cancelling…');
                  }}
                >
                  <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <rect x="6" y="6" width="12" height="12" rx="2" />
                  </svg>
                  {isBatchRunning ? 'Cancel batch' : 'Cancel enhancement'}
                </button>
              </div>
            ) : isBatchTab ? (
              <div className="m3-inspector-actions-row">
                <button
                  type="button"
                  className="m3-btn m3-btn-filled m3-action-primary"
                  disabled={
                    isZipping ||
                    batchItems.length === 0 ||
                    (batchPendingCount === 0 && batchDoneCount === 0)
                  }
                  onClick={() => void handleBatchRun()}
                >
                  <svg className="m3-btn-icon m3-icon-bolt" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
                  </svg>
                  {batchPrimaryLabel}
                </button>
                <button
                  type="button"
                  className="m3-btn m3-btn-secondary m3-action-auto"
                  disabled={isZipping || batchDoneCount === 0}
                  onClick={() => void handleBatchDownloadZip()}
                >
                  <svg className="m3-btn-icon" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                    <polyline points="7 10 12 15 17 10" />
                    <line x1="12" y1="15" x2="12" y2="3" />
                  </svg>
                  {batchZipLabel}
                </button>
                {!isBatchEmptyStage && (
                  <button
                    type="button"
                    className="m3-btn m3-btn-tonal m3-sheet-toggle-btn"
                    aria-expanded={mobileSheetOpen}
                    aria-label={mobileSheetOpen ? 'Collapse controls panel' : 'Expand controls panel'}
                    title={mobileSheetOpen ? 'Collapse controls panel' : 'Expand controls panel'}
                    onClick={() => setMobileSheetOpen((v) => !v)}
                  >
                    <svg
                      width="18"
                      height="18"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2.2"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      aria-hidden="true"
                      style={{
                        transform: mobileSheetOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                        transition: 'transform 200ms var(--md-spring-spatial)',
                      }}
                    >
                      <polyline points="18 15 12 9 6 15" />
                    </svg>
                  </button>
                )}
              </div>
            ) : (
              <div className="m3-inspector-actions-row">
                <button
                  type="button"
                  className="m3-btn m3-btn-filled m3-action-primary"
                  disabled={!origImageData}
                  onClick={handleEnhance}
                  title="Enhance image (Ctrl+E)"
                >
                  <svg className="m3-btn-icon m3-icon-bolt" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2" />
                  </svg>
                  Enhance image
                </button>
                <button
                  type="button"
                  className="m3-btn m3-btn-secondary m3-action-auto"
                  disabled={!origImageData || isProcessing}
                  onClick={handleAutoEnhance}
                  title="Auto-tune from diagnostics and enhance (Ctrl+A)"
                >
                  <svg className="m3-btn-icon m3-icon-spark" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M12 3l1.9 5.8a2 2 0 0 0 1.3 1.3L21 12l-5.8 1.9a2 2 0 0 0-1.3 1.3L12 21l-1.9-5.8a2 2 0 0 0-1.3-1.3L3 12l5.8-1.9a2 2 0 0 0 1.3-1.3L12 3z" />
                  </svg>
                  Auto
                </button>
                <button
                  type="button"
                  className="m3-btn m3-btn-tonal m3-sheet-toggle-btn"
                  aria-expanded={mobileSheetOpen}
                  aria-label={mobileSheetOpen ? 'Collapse controls panel' : 'Expand controls panel'}
                  title={mobileSheetOpen ? 'Collapse controls panel' : 'Expand controls panel'}
                  onClick={() => setMobileSheetOpen((v) => !v)}
                >
                  <svg
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2.2"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                    style={{
                      transform: mobileSheetOpen ? 'rotate(180deg)' : 'rotate(0deg)',
                      transition: 'transform 200ms var(--md-spring-spatial)',
                    }}
                  >
                    <polyline points="18 15 12 9 6 15" />
                  </svg>
                </button>
              </div>
            )}
          </div>

          <div
            className="m3-inspector-scroll"
            ref={inspectorScrollRef}
            onScroll={(e) => setInspectorScrolled(e.currentTarget.scrollTop > 4)}
          >
            <h2 className="m3-tab-heading">{TAB_TITLES[activeTab]}</h2>

            {/* TAB 1: PROFILES */}
            {activeTab === 'Profiles' && (
              <div className="m3-tab-stack">
                <ParameterCard
                  title="Execution engine"
                  subtitle="Mode & output scale"
                  helpText={
                    'Processing engine and magnification scale.\n\n' +
                    'PureDSP: deterministic math DSP, fastest, runs natively in browser.\n' +
                    'Neural AI: runs ONNX super-resolution directly in your browser (WebGPU with WASM fallback).\n' +
                    'Hybrid: ONNX super-resolution followed by full PureDSP color, contrast, pyramid, and portrait refinement.\n\n' +
                    'Scale 1.0× keeps original dimensions, 2.0× doubles width and height, up to 4.0×.'
                  }
                  onShowHelp={showHelp}
                >
                  <SegmentedOption<EngineModeLabel>
                    label="Processing engine"
                    value={modeLabel as EngineModeLabel}
                    disabled={isProcessing}
                    onShowHelp={showHelp}
                    helpText={
                      'Choose how images are scaled and enhanced.\n\n' +
                      'PureDSP: Pure mathematical signal processing — fastest speed and full control without downloading AI weights.\n' +
                      'Neural AI: Runs a cached ONNX deep super-resolution model for hallucinated fine texture, plus optional pyramid polish.\n' +
                      'Hybrid: Combines ONNX super-resolution with full PureDSP denoising, tone recovery, color grading, and portrait retouching.'
                    }
                    choices={[
                      {
                        id: 'PureDSP',
                        label: 'PureDSP',
                        hint: 'Deterministic math DSP — fastest, works without AI weights.',
                      },
                      {
                        id: 'Neural AI',
                        label: 'Neural AI',
                        disabled: !anySrCached,
                        title: !anySrCached
                          ? 'Download or import an upscaler model in Neural models below first'
                          : 'ONNX deep super-resolution + optional pyramid polish.',
                        hint: 'ONNX deep super-resolution with optional multiscale pyramid polish.',
                      },
                      {
                        id: 'Hybrid',
                        label: 'Hybrid',
                        disabled: !anySrCached,
                        title: !anySrCached
                          ? 'Download or import an upscaler model in Neural models below first'
                          : 'ONNX super-resolution paired with the full PureDSP color, denoise, and tone pipeline.',
                        hint: 'ONNX super-resolution combined with full PureDSP color, tone, and denoise refinement.',
                      },
                    ]}
                    onChange={(m) => updateConfig('mode', MODE_LABEL_TO_ENUM[m])}
                  />
                  {!anySrCached && (
                    <p className="m3-field-note">
                      Download or import an upscaler model in Neural models below to unlock Neural AI &amp; Hybrid.
                    </p>
                  )}
                  <LabeledSlider
                    label="Magnification scale"
                    value={config.scale}
                    defaultValue={DEFAULTS.scale}
                    min={1.0}
                    max={4.0}
                    step={0.5}
                    isFloat
                    unit="×"
                    hint="Resizes output dimensions from 1.0× (in-place cleanup) up to 4.0× enlargement."
                    helpText={
                      'Controls the final output resolution multiplier.\n\n' +
                      '1.0× keeps the original width and height for pure denoising, sharpening, and color grading.\n' +
                      '2.0× doubles width and height (4× pixels) — ideal balance of speed and clarity.\n' +
                      '3.0×–4.0× maximizes print/crop detail (watch Memory guard on large photos).'
                    }
                    onShowHelp={showHelp}
                    disabled={isProcessing}
                    onChange={(v) => updateConfig('scale', v)}
                  />
                  <SwitchToggle
                    label="Auto-detect content style"
                    checked={config.auto_style}
                    hint="Automatically picks Photo, Anime, or Manga tuning from image signals."
                    helpText={
                      'Uses dual-scale analysis (5-bit palette compactness plus native 1:1 dark/white ink line ridges, flat plateaus, and halftone screentone oscillation) to classify Photo, Anime, or Manga.\n\n' +
                      'Works in all engines: in PureDSP it applies the matching style profile, and in Neural AI / Hybrid it also switches to a cached Photo, Anime, or Manga ONNX model when confidence ≥ 60%.'
                    }
                    onShowHelp={showHelp}
                    disabled={isProcessing}
                    onChange={(v) => updateConfig('auto_style', v)}
                  />
                  {!isPureDSP && (
                    <>
                      <SegmentedOption<SrStyle>
                        label="Neural style"
                        value={config.sr_style}
                        hasActiveSelection={
                          config.sr_style === 'photo'
                            ? anyPhotoSrCached
                            : config.sr_style === 'anime'
                              ? animeSrCached
                              : mangaSrCached
                        }
                        disabled={!neuralControlsEnabled}
                        onShowHelp={showHelp}
                        helpText={
                          'Selects the domain specialization of the neural upscaler.\n\n' +
                          'Photo: Real-world camera textures like skin, hair, fabric, foliage, and stone.\n' +
                          'Anime: Cel-shaded illustration, clean ink linework, and flat color gradients.\n' +
                          'Manga: Dedicated monochrome ink strokes, speech bubbles, and halftone screentones.'
                        }
                        choices={[
                          {
                            id: 'photo',
                            label: 'Photo',
                            disabled: !anyPhotoSrCached,
                            title: !anyPhotoSrCached
                              ? 'Download or import a photo model in Neural models first'
                              : 'Photographic upscalers (2× & 4×) for real-world textures and portraits.',
                            hint: 'Photographic models (2× & 4×) for camera grain, skin, and textures.',
                          },
                          {
                            id: 'anime',
                            label: 'Anime',
                            disabled: !animeSrCached,
                            title: !animeSrCached
                              ? 'Download or import an Anime model in Neural models first'
                              : 'Illustration upscalers (2× & 4×) for crisp ink lines and flat color.',
                            hint: 'Clean ink linework and smooth cel-shaded regions without grain.',
                          },
                          {
                            id: 'manga',
                            label: 'Manga',
                            disabled: !mangaSrCached,
                            title: !mangaSrCached
                              ? 'Download or import MangaJaNai 2× or 4× in Neural models first'
                              : 'MangaJaNai models trained on halftone screentones and monochrome ink.',
                            hint: 'MangaJaNai screentone & crisp black-and-white ink preservation.',
                          },
                        ]}
                        onChange={(st) => {
                          if (st === 'photo' && modelStatuses) {
                            const firstPhoto = findFirstCachedPhotoModel(modelStatuses);
                            if (!isModelCached(PHOTO_MODEL_TO_KEY[config.photo_sr_model]) && firstPhoto) {
                              updateConfig('photo_sr_model', firstPhoto);
                            }
                          } else if (st === 'anime' && modelStatuses) {
                            const firstAnime = findFirstCachedAnimeModel(modelStatuses);
                            if (!isModelCached(ANIME_MODEL_TO_KEY[config.anime_sr_model]) && firstAnime) {
                              updateConfig('anime_sr_model', firstAnime);
                            }
                          } else if (st === 'manga' && modelStatuses) {
                            const firstManga = findFirstCachedMangaModel(modelStatuses);
                            if (!isModelCached(MANGA_MODEL_TO_KEY[config.manga_sr_model]) && firstManga) {
                              updateConfig('manga_sr_model', firstManga);
                            }
                          }
                          updateConfig('sr_style', st);
                        }}
                      />
                      {config.sr_style === 'photo' && (
                        <SegmentedOption<PhotoSrModel>
                          label="Photo upscaler"
                          layout="grid"
                          value={config.photo_sr_model}
                          hasActiveSelection={isModelCached(PHOTO_MODEL_TO_KEY[config.photo_sr_model])}
                          disabled={!neuralControlsEnabled}
                          onShowHelp={showHelp}
                          helpText={
                            'Pick which cached photographic ONNX model to run.\n\n' +
                            '4× models: Real-ESRGAN (4.9 MB), SPAN 4× (1.7 MB), Nomos2 MoSR (17.3 MB), UltraSharp V2 (29.9 MB), and RealPLKSR (29.7 MB).\n' +
                            'Native 2× models: SPAN 2× (1.7 MB) and NomosUni 2× (2.4 MB) for fast direct 2× scaling.'
                          }
                          choices={PHOTO_SR_OPTIONS.map((m) => {
                            const modelCached = isModelCached(PHOTO_MODEL_TO_KEY[m.id]);
                            return {
                              id: m.id,
                              label: m.label,
                              disabled: !modelCached,
                              title: modelCached
                                ? m.tip
                                : `${MODEL_REGISTRY[PHOTO_MODEL_TO_KEY[m.id]].label} is not downloaded — download or import it in Neural models`,
                              hint: m.hint,
                            };
                          })}
                          onChange={(m) => updateConfig('photo_sr_model', m)}
                        />
                      )}
                      {config.sr_style === 'anime' && (
                        <SegmentedOption<AnimeSrModel>
                          label="Anime upscaler"
                          value={config.anime_sr_model}
                          hasActiveSelection={isModelCached(ANIME_MODEL_TO_KEY[config.anime_sr_model])}
                          disabled={!neuralControlsEnabled}
                          onShowHelp={showHelp}
                          helpText={
                            'Pick which cached anime ONNX model to run.\n\n' +
                            'AnimeV3 4× (2.5 MB): Ultra-compact 4× cel-shading and linework upscaler.\n' +
                            'AnimeSharp V2 2× (17.4 MB): High-clarity native 2× MoSR model for crisp artwork.'
                          }
                          choices={ANIME_SR_OPTIONS.map((m) => {
                            const modelCached = isModelCached(ANIME_MODEL_TO_KEY[m.id]);
                            return {
                              id: m.id,
                              label: m.label,
                              disabled: !modelCached,
                              title: modelCached
                                ? m.tip
                                : `${MODEL_REGISTRY[ANIME_MODEL_TO_KEY[m.id]].label} is not downloaded — download or import it in Neural models`,
                              hint: m.hint,
                            };
                          })}
                          onChange={(m) => updateConfig('anime_sr_model', m)}
                        />
                      )}
                      {config.sr_style === 'manga' && (
                        <SegmentedOption<MangaSrModel>
                          label="Manga upscaler"
                          value={config.manga_sr_model}
                          hasActiveSelection={isModelCached(MANGA_MODEL_TO_KEY[config.manga_sr_model])}
                          disabled={!neuralControlsEnabled}
                          onShowHelp={showHelp}
                          helpText={
                            'Pick which cached MangaJaNai ONNX model to run.\n\n' +
                            'MangaJaNai 2× (67.2 MB): Native 2× scaling trained on halftone screentones and sharp manga ink.\n' +
                            'MangaJaNai 4× (67.2 MB): Full 4× upscaling for low-resolution manga scans.'
                          }
                          choices={MANGA_SR_OPTIONS.map((m) => {
                            const modelCached = isModelCached(MANGA_MODEL_TO_KEY[m.id]);
                            return {
                              id: m.id,
                              label: m.label,
                              disabled: !modelCached,
                              title: modelCached
                                ? m.tip
                                : `${MODEL_REGISTRY[MANGA_MODEL_TO_KEY[m.id]].label} is not downloaded — download or import it in Neural models`,
                              hint: m.hint,
                            };
                          })}
                          onChange={(m) => updateConfig('manga_sr_model', m)}
                        />
                      )}
                      <div className="m3-inline-action-row">
                        <span className="m3-field-note">
                          {activeSrCached
                            ? `Active: ${MODEL_REGISTRY[activeNeuralModelKey].label} (~${formatBytes(MODEL_REGISTRY[activeNeuralModelKey].approxBytes)})`
                            : 'Select a downloaded model in Neural models below'}
                        </span>
                        {activeSrCached && (
                          <div className="m3-inline-action-btns">
                            <button
                              type="button"
                              className="m3-model-help-btn"
                              aria-label={`About ${MODEL_REGISTRY[activeNeuralModelKey].label}`}
                              title={`About ${MODEL_REGISTRY[activeNeuralModelKey].label}`}
                              onClick={showActiveModelHelp}
                            >
                              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                                <circle cx="12" cy="12" r="10" />
                                <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
                                <path d="M12 17h.01" />
                              </svg>
                            </button>
                          </div>
                        )}
                      </div>
                    </>
                  )}
                </ParameterCard>

                <ParameterCard
                  title="Optimized profiles"
                  subtitle="One-click presets"
                  helpText={
                    'One-click parameter sets.\n\n' +
                    'Each profile cleanly configures sharpening (CAS/RCAS), denoising (SWGF/BayesShrink), pyramid detail (Band-Gain/Fast LLF), dehazing (CAP), tone curve (Standard/AgX), and color space (Oklab/Okhsl/JzAzBz) for that scene.\n' +
                    'Fast bypasses heavy analysis and pyramid stages for maximum speed.'
                  }
                  onShowHelp={showHelp}
                >
                  <div className="m3-preset-row">
                    <PresetPicker
                      values={presetNames}
                      value={presetLabel}
                      descriptions={PRESET_SUMMARIES}
                      disabled={isProcessing}
                      onChange={handlePresetChange}
                      onOpenChange={setPresetOpen}
                    />
                    <button
                      type="button"
                      className="m3-btn m3-btn-sm m3-btn-outlined"
                      disabled={isProcessing}
                      title="Restore all sliders and toggles to Balanced defaults (Ctrl+R)"
                      onClick={handleReset}
                    >
                      Reset
                    </button>
                  </div>
                  {PRESET_SUMMARIES[presetLabel.toLowerCase()] && (
                    <p className="m3-field-note">{PRESET_SUMMARIES[presetLabel.toLowerCase()]}</p>
                  )}
                </ParameterCard>

                <DiagnosticsHUDCard
                  diagnostics={diagnostics}
                  disabled={isProcessing || !origImageData}
                  onApplyAutoTune={handleApplyAutoTune}
                  onShowHelp={showHelp}
                />

                <NeuralModelsCard
                  disabled={isProcessing}
                  refreshSignal={modelRefreshSignal}
                  onShowHelp={showHelp}
                  onStatus={setStatusText}
                  onCacheChange={handleModelCacheChange}
                  onDownloadProgress={setCardDlRatio}
                />

                <ParameterCard
                  title="Performance & export"
                  subtitle="Stages, memory & format"
                  helpText={
                    'Pipeline stage toggles, memory safety limit, and output format.\n\n' +
                    'Controls which analysis masks and HDR stages run during enhancement, plus memory limits and file format for saving.'
                  }
                  onShowHelp={showHelp}
                >
                  <SwitchToggle
                    label="Signal diagnostics"
                    checked={config.enable_diagnostics}
                    hint="Measures noise, blur, haze, PIQE, and FISH to guide filters."
                    helpText={
                      'Analyzes wavelet noise sigma, Laplacian blur, haze density, PIQE perceptual distortion, and FISH sharpness.\n\n' +
                      'Disabling skips analysis to shave a few milliseconds off processing.'
                    }
                    onShowHelp={showHelp}
                    disabled={isProcessing}
                    onChange={(v) => updateConfig('enable_diagnostics', v)}
                  />
                  <SwitchToggle
                    label="Semantic region guidance"
                    checked={config.enable_semantic_guidance}
                    hint="Varies sharpening and denoising across sky, foliage, skin, and edges."
                    helpText={
                      'Builds smooth semantic masks for sky, foliage, skin, shadows, and structural edges.\n\n' +
                      'Applies stronger denoising to flat skies while protecting sharp foliage and architectural edges.'
                    }
                    onShowHelp={showHelp}
                    disabled={isProcessing}
                    onChange={(v) => updateConfig('enable_semantic_guidance', v)}
                  />
                  <SwitchToggle
                    label="BIMEF dynamic range fusion"
                    checked={config.enable_contrast}
                    hint="Blends synthetic multi-exposure frames to lift midtones evenly."
                    helpText={
                      'Bio-Inspired Multi-Exposure Fusion uses a camera response model to brighten dim midtones and shadows without blowing out bright areas.'
                    }
                    onShowHelp={showHelp}
                    disabled={!dspControlsEnabled}
                    onChange={(v) => updateConfig('enable_contrast', v)}
                  />
                  {!isPureDSP && (
                    <SwitchToggle
                      label="2× neural fast path"
                      checked={config.enable_fast_2x}
                      hint="Halves input before 4× inference for ~4× faster 2× upscaling (native 2× models skip this)."
                      helpText={
                        'When scaling to 2.0× or less with a native 4× model, pre-downscales the input to 0.5× before inference.\n\n' +
                        'Reduces tile count and processing time by ~75%. Native 2× models (SPAN 2×, NomosUni 2×, AnimeSharp 2×, MangaJaNai 2×) automatically stay at full 1:1 input resolution.'
                      }
                      onShowHelp={showHelp}
                      disabled={!neuralControlsEnabled}
                      onChange={(v) => updateConfig('enable_fast_2x', v)}
                    />
                  )}
                  <SwitchToggle
                    label="Memory guard"
                    checked={config.enable_memory_guard}
                    disabled={isProcessing}
                    onShowHelp={showHelp}
                    helpText={
                      'Optional safety cap on input and scaled output megapixels (width × height).\n\n' +
                      'Off by default in all modes; turn on to prevent browser tab crashes when scaling very large images.'
                    }
                    onChange={(v) => updateConfig('enable_memory_guard', v)}
                  />
                  {config.enable_memory_guard && (
                    <LabeledSlider
                      label="Memory guard limit"
                      value={config.max_megapixels}
                      defaultValue={DEFAULTS.max_megapixels}
                      min={10}
                      max={160}
                      step={10}
                      unit=" MP"
                      hint="Caps maximum output pixel count to prevent browser tab crashes."
                      helpText={
                        'Safety limit on input and scaled output megapixels (width × height).\n\n' +
                        'Raise above 60 MP if enhancing large high-resolution photos at 3×–4× on a desktop with plenty of RAM.'
                      }
                      onShowHelp={showHelp}
                      disabled={isProcessing}
                      onChange={(v) => updateConfig('max_megapixels', v)}
                    />
                  )}
                  <SegmentedOption<OutputFormat>
                    label="Export format"
                    value={config.output_format}
                    disabled={isProcessing}
                    onShowHelp={showHelp}
                    helpText={
                      'File format used when clicking Save.\n\n' +
                      'PNG: Lossless quality and preserves transparency (largest file size).\n' +
                      'JPEG: High-efficiency 95% quality for photos without transparency.\n' +
                      'WebP: Modern 95% quality with smaller files and full transparency support.'
                    }
                    choices={[
                      { id: 'PNG', label: 'PNG', hint: 'Lossless compression with full alpha transparency.' },
                      { id: 'JPEG', label: 'JPEG', hint: 'Compact 95% quality lossy format for everyday photo sharing.' },
                      { id: 'WebP', label: 'WebP', hint: 'Modern 95% quality format with smaller files & transparency.' },
                    ]}
                    onChange={(fmt) => updateConfig('output_format', fmt)}
                  />
                </ParameterCard>
              </div>
            )}

            {/* TAB 2: DETAIL */}
            {activeTab === 'Detail' && (
              <div className="m3-tab-stack">
                <ParameterCard
                  title="Detail clarity"
                  subtitle={config.sharpen_method === 'rcas' ? 'FidelityFX RCAS' : 'Adaptive sharpening'}
                  helpText="Final edge sharpening applied after upscaling and tone mapping to crisp up fine details without overshoot halos."
                  onShowHelp={showHelp}
                >
                  <SegmentedOption<SharpenMethod>
                    label="Sharpening algorithm"
                    value={config.sharpen_method}
                    disabled={!dspControlsEnabled}
                    onShowHelp={showHelp}
                    helpText={
                      'Chooses the edge sharpening filter.\n\n' +
                      'CAS: Classic Contrast Adaptive Sharpening for uniform crispness on text, diagrams, and clean renders.\n' +
                      'RCAS: AMD FidelityFX Robust CAS adds peak limiting and noise-floor gating so grain is not amplified.'
                    }
                    choices={[
                      {
                        id: 'cas',
                        label: 'CAS',
                        hint: 'Uniform contrast-adaptive sharpening — crisp on text and clean graphics.',
                      },
                      {
                        id: 'rcas',
                        label: 'RCAS',
                        hint: 'FidelityFX Robust CAS with noise-floor gating to avoid boosting grain.',
                      },
                    ]}
                    onChange={(m) => updateConfig('sharpen_method', m)}
                  />
                  <LabeledSlider
                    label="Sharpening strength"
                    value={config.sharpen_strength}
                    defaultValue={DEFAULTS.sharpen_strength}
                    min={0.0}
                    max={3.0}
                    step={0.1}
                    isFloat
                    hint="Controls final edge crispness; set to 0 to skip sharpening."
                    helpText={
                      'Adjusts sharpening gain after scaling.\n\n' +
                      '0.6–1.3 works naturally for most photos; higher values accentuate fine textures and foliage.'
                    }
                    onShowHelp={showHelp}
                    disabled={!dspControlsEnabled}
                    onChange={(v) => updateConfig('sharpen_strength', v)}
                  />
                </ParameterCard>

                <ParameterCard
                  title="Laplacian pyramid"
                  subtitle={
                    !config.enable_pyramid
                      ? 'Disabled'
                      : config.pyramid_method === 'fast_llf'
                        ? 'Aubry Fast LLF'
                        : '4-octave synthesis'
                  }
                  helpText={
                    'Splits the image into spatial detail scales (L1 fine texture, L2 structure, G3 base illumination) so subtle and bold details can be tuned independently.'
                  }
                  onShowHelp={showHelp}
                >
                  <SwitchToggle
                    label="Enable multiscale pyramid"
                    checked={config.enable_pyramid}
                    hint="Enhances micro-texture and structural depth across spatial scales."
                    helpText={
                      'Separates fine surface textures from larger object contours for natural depth.\n\n' +
                      'Turn off for pixel art or maximum speed.'
                    }
                    onShowHelp={showHelp}
                    disabled={isProcessing}
                    onChange={(v) => updateConfig('enable_pyramid', v)}
                  />
                  {config.enable_pyramid && (
                    <>
                      <SegmentedOption<PyramidMethod>
                        label="Pyramid algorithm"
                        value={config.pyramid_method}
                        disabled={isProcessing}
                        onShowHelp={showHelp}
                        helpText={
                          'Selects how local contrast bands are remapped.\n\n' +
                          'Band-Gain: Fast 4-octave frequency transfer — crisp and responsive.\n' +
                          'Fast LLF: Aubry sampled Local Laplacian Filter across 8 intensity levels for halo-free micro-contrast.'
                        }
                        choices={[
                          {
                            id: 'band',
                            label: 'Band-Gain',
                            hint: 'Fast 4-octave detail boost — crisp everyday clarity.',
                          },
                          {
                            id: 'fast_llf',
                            label: 'Fast LLF',
                            hint: 'Aubry Local Laplacian remapping for halo-free depth & clarity.',
                          },
                        ]}
                        onChange={(m) => updateConfig('pyramid_method', m)}
                      />
                      <LabeledSlider
                        label="Micro-texture detail (L1)"
                        value={config.pyramid_micro_texture}
                        defaultValue={DEFAULTS.pyramid_micro_texture}
                        min={0.5}
                        max={2.0}
                        step={0.05}
                        isFloat
                        hint="Boosts (>1.0) or softens (<1.0) ultra-fine grain like fabric, pores, and leaves."
                        helpText={
                          'Controls the finest frequency octave (L1).\n\n' +
                          'Values above 1.0 bring out crisp surface weave, feathers, and bark; values below 1.0 gently soften high-frequency clutter.'
                        }
                        onShowHelp={showHelp}
                        disabled={isProcessing}
                        onChange={(v) => updateConfig('pyramid_micro_texture', v)}
                      />
                      <LabeledSlider
                        label="Structural contours (L2)"
                        value={config.pyramid_structure_boost}
                        defaultValue={DEFAULTS.pyramid_structure_boost}
                        min={0.8}
                        max={1.8}
                        step={0.05}
                        isFloat
                        hint="Adds medium-scale local contrast to object edges and architectural shapes."
                        helpText={
                          'Shapes mid-frequency contours (L2) to give subjects stronger three-dimensional separation without exaggerating tiny sensor noise.'
                        }
                        onShowHelp={showHelp}
                        disabled={isProcessing}
                        onChange={(v) => updateConfig('pyramid_structure_boost', v)}
                      />
                      <LabeledSlider
                        label="Dynamic range compression (G3)"
                        value={config.pyramid_dynamic_range}
                        defaultValue={DEFAULTS.pyramid_dynamic_range}
                        min={0.0}
                        max={1.0}
                        step={0.05}
                        isFloat
                        hint="Evens out broad bright-to-dark exposure jumps across the scene."
                        helpText={
                          'Compresses coarse base illumination (G3) so harsh sunlit backgrounds and shadowed foregrounds sit closer together.'
                        }
                        onShowHelp={showHelp}
                        disabled={isProcessing}
                        onChange={(v) => updateConfig('pyramid_dynamic_range', v)}
                      />
                    </>
                  )}
                </ParameterCard>

                <ParameterCard
                  title="Pre-restoration"
                  subtitle="Anti-aliasing & deblur"
                  helpText="Conditioning filters applied before upscaling to clean compression artifacts, jagged diagonals, and soft optical focus."
                  onShowHelp={showHelp}
                >
                  <LabeledSlider
                    label="Subpixel anti-aliasing"
                    value={config.depixel_strength}
                    defaultValue={DEFAULTS.depixel_strength}
                    min={0}
                    max={100}
                    step={5}
                    hint="Smooths jagged stair-steps and JPEG 8×8 compression seams before scaling."
                    helpText={
                      'Directional subpixel interpolation dissolves blocky low-res edges and JPEG ringing before enlargement.\n\n' +
                      'Great for compressed web screenshots and old JPEGs.'
                    }
                    onShowHelp={showHelp}
                    disabled={isProcessing}
                    onChange={(v) => updateConfig('depixel_strength', v)}
                  />
                  <LabeledSlider
                    label="Shock deblur strength"
                    value={config.deblur_strength}
                    defaultValue={DEFAULTS.deblur_strength}
                    min={0}
                    max={100}
                    step={5}
                    hint="Tightens soft lens focus or slight motion smear along edges."
                    helpText={
                      'Structure-tensor steered morphological shock filter steepens blurry edge slopes.\n\n' +
                      'Keep moderate (10–35) for natural photos; high settings produce bold graphic outlines.'
                    }
                    onShowHelp={showHelp}
                    disabled={isProcessing}
                    onChange={(v) => updateConfig('deblur_strength', v)}
                  />
                </ParameterCard>
              </div>
            )}

            {/* TAB 3: CLEAN */}
            {activeTab === 'Clean' && (
              <div className="m3-tab-stack">
                <ParameterCard
                  title="Structural denoise"
                  subtitle={
                    !config.enable_denoise
                      ? 'Disabled'
                      : config.denoise_method === 'bayes'
                        ? 'BayesShrink wavelet'
                        : config.denoise_method === 'swgf'
                          ? 'Side-window guided'
                          : 'Side window filter'
                  }
                  helpText="Pre-upscale noise suppression tuned to strip sensor grain and color speckle while keeping true object edges intact."
                  onShowHelp={showHelp}
                >
                  <SwitchToggle
                    label="Enable denoiser"
                    checked={config.enable_denoise}
                    hint="Removes grain and compression speckle before scaling (auto-skips clean images)."
                    helpText={
                      'Strips high-ISO grain before upscaling so the upscaler does not sharpen noise.\n\n' +
                      'Automatically skipped when Signal Diagnostics sees an already clean photo (noise σ < 2.0 at low intensity).'
                    }
                    onShowHelp={showHelp}
                    disabled={!dspControlsEnabled}
                    onChange={(v) => updateConfig('enable_denoise', v)}
                  />
                  {config.enable_denoise && (
                    <>
                      <SegmentedOption<DenoiseMethod>
                        label="Denoise algorithm"
                        value={config.denoise_method}
                        disabled={!dspControlsEnabled}
                        onShowHelp={showHelp}
                        helpText={
                          'Selects the edge-preserving denoiser.\n\n' +
                          'SWF: Fast 8-direction half-window average.\n' +
                          'SWGF: Side-window local-linear guided filter for cleaner edges without halos.\n' +
                          'Bayes: 2-level Haar wavelet BayesShrink driven by measured noise sigma — strongest on grainy night/ISO shots.'
                        }
                        choices={[
                          {
                            id: 'swf',
                            label: 'SWF',
                            hint: 'Fast 8-direction half-window smoothing that stops at edges.',
                          },
                          {
                            id: 'swgf',
                            label: 'SWGF',
                            hint: 'Side-window guided filter for crisp, halo-free edge preservation.',
                          },
                          {
                            id: 'bayes',
                            label: 'Bayes',
                            hint: 'Haar wavelet thresholding — best for heavy low-light or JPEG noise.',
                          },
                        ]}
                        onChange={(m) => updateConfig('denoise_method', m)}
                      />
                      <LabeledSlider
                        label="Cleaning power"
                        value={config.denoise_intensity}
                        defaultValue={DEFAULTS.denoise_intensity}
                        min={10}
                        max={100}
                        step={5}
                        hint="Controls noise-removal strength; higher values smooth stronger grain."
                        helpText={
                          'Scales filter radius and wavelet threshold.\n\n' +
                          '20–35 cleans mild camera noise; 50–75 handles dim indoor and night shots.'
                        }
                        onShowHelp={showHelp}
                        disabled={!dspControlsEnabled}
                        onChange={(v) => updateConfig('denoise_intensity', v)}
                      />
                    </>
                  )}
                </ParameterCard>

                <ParameterCard
                  title="Atmospheric dehazing"
                  subtitle={
                    !config.enable_dehaze
                      ? 'Disabled'
                      : config.dehaze_method === 'cap'
                        ? 'Color attenuation prior'
                        : 'Dark channel prior'
                  }
                  helpText="Estimates and removes atmospheric scattering to restore contrast and distant clarity in misty landscapes or turbid underwater shots."
                  onShowHelp={showHelp}
                >
                  <SwitchToggle
                    label="Enable dehazing"
                    checked={config.enable_dehaze}
                    hint="Clears distant fog, mist, smoke, and flat washed-out air veil."
                    helpText="Uses guided depth/transmission estimation to cut through atmospheric haze without crushing foreground shadows."
                    onShowHelp={showHelp}
                    disabled={isProcessing}
                    onChange={(v) => updateConfig('enable_dehaze', v)}
                  />
                  {config.enable_dehaze && (
                    <>
                      <SegmentedOption<DehazeMethod>
                        label="Dehaze algorithm"
                        value={config.dehaze_method}
                        disabled={isProcessing}
                        onShowHelp={showHelp}
                        helpText={
                          'Chooses the haze depth estimator.\n\n' +
                          'DCP: Classic Dark Channel Prior — strong dehazing for dense mist.\n' +
                          'CAP: Color Attenuation Prior models depth from brightness minus saturation for cleaner blue skies.'
                        }
                        choices={[
                          {
                            id: 'dcp',
                            label: 'DCP',
                            hint: 'Dark Channel Prior — strong clearing for dense fog and smog.',
                          },
                          {
                            id: 'cap',
                            label: 'CAP',
                            hint: 'Color Attenuation Prior — faster depth model with fewer sky halos.',
                          },
                        ]}
                        onChange={(m) => updateConfig('dehaze_method', m)}
                      />
                      <LabeledSlider
                        label="Dehazing strength"
                        value={config.dehaze_strength}
                        defaultValue={DEFAULTS.dehaze_strength}
                        min={0.0}
                        max={1.0}
                        step={0.05}
                        isFloat
                        hint="Controls how aggressively atmospheric haze is stripped away."
                        helpText={
                          '0.3–0.5 restores natural distant clarity while keeping realistic atmospheric depth; 0.7+ clears heavy fog.'
                        }
                        onShowHelp={showHelp}
                        disabled={isProcessing}
                        onChange={(v) => updateConfig('dehaze_strength', v)}
                      />
                    </>
                  )}
                </ParameterCard>
              </div>
            )}

            {/* TAB 4: COLOR */}
            {activeTab === 'Color' && (
              <div className="m3-tab-stack">
                <ParameterCard
                  title="Dynamic range & exposure"
                  subtitle="Tone fusion"
                  helpText="Balances bright highlights, midtones, deep shadows, and filmic display tone curves."
                  onShowHelp={showHelp}
                >
                  <LabeledSlider
                    label="HDR dynamic range boost"
                    value={config.contrast_boost}
                    defaultValue={DEFAULTS.contrast_boost}
                    min={1.0}
                    max={4.0}
                    step={0.1}
                    isFloat
                    hint="Controls BIMEF exposure fusion strength to open up midtones."
                    helpText={
                      'Sets the exposure ratio synthesized by BIMEF.\n\n' +
                      'Requires "BIMEF dynamic range fusion" enabled in Profiles. Values around 1.5–2.1 add clean HDR richness.'
                    }
                    onShowHelp={showHelp}
                    disabled={!dspControlsEnabled}
                    onChange={(v) => updateConfig('contrast_boost', v)}
                  />
                  <LabeledSlider
                    label="Exposure offset"
                    value={config.brightness_shift}
                    defaultValue={DEFAULTS.brightness_shift}
                    min={-50}
                    max={50}
                    step={5}
                    hint="Shifts overall brightness darker (-) or brighter (+)."
                    helpText="Adds a direct linear luminance bias across the whole image before final sharpening."
                    onShowHelp={showHelp}
                    disabled={!dspControlsEnabled}
                    onChange={(v) => updateConfig('brightness_shift', v)}
                  />
                  <SwitchToggle
                    label="Local tone & highlight recovery"
                    checked={config.enable_local_tone}
                    hint="Tames bright highlights while lifting crushed shadow areas locally."
                    helpText="Applies edge-aware local luminance remapping so bright windows/clouds keep texture while dark foregrounds brighten."
                    onShowHelp={showHelp}
                    disabled={!dspControlsEnabled}
                    onChange={(v) => updateConfig('enable_local_tone', v)}
                  />
                  {config.enable_local_tone && (
                    <>
                      <LabeledSlider
                        label="Local tone strength"
                        value={config.local_tone_strength}
                        defaultValue={DEFAULTS.local_tone_strength}
                        min={0.0}
                        max={1.0}
                        step={0.05}
                        isFloat
                        hint="Blends local highlight/shadow remapping with the unmapped tone."
                        helpText="Overall mix factor controlling how strongly Local Tone Mapping reshapes image contrast."
                        onShowHelp={showHelp}
                        disabled={!dspControlsEnabled}
                        onChange={(v) => updateConfig('local_tone_strength', v)}
                      />
                      <LabeledSlider
                        label="Highlight recovery"
                        value={config.highlight_recovery}
                        defaultValue={DEFAULTS.highlight_recovery}
                        min={0.0}
                        max={1.0}
                        step={0.05}
                        isFloat
                        hint="Compresses near-white peaks to rescue sky, cloud, and skin highlights."
                        helpText="Gently rolls down high-luminance values to recover subtle detail in bright sunlit scenes."
                        onShowHelp={showHelp}
                        disabled={!dspControlsEnabled}
                        onChange={(v) => updateConfig('highlight_recovery', v)}
                      />
                      <LabeledSlider
                        label="Shadow toe boost"
                        value={config.shadow_boost}
                        defaultValue={DEFAULTS.shadow_boost}
                        min={0.0}
                        max={1.0}
                        step={0.05}
                        isFloat
                        hint="Selectively lifts deep shadows to uncover dark foreground detail."
                        helpText="Raises dark luminance values smoothly; keep lower for moody night/noir shots and higher for backlit subjects."
                        onShowHelp={showHelp}
                        disabled={!dspControlsEnabled}
                        onChange={(v) => updateConfig('shadow_boost', v)}
                      />
                    </>
                  )}
                  <SegmentedOption<ToneTransform>
                    label="Display transform"
                    value={config.tone_transform}
                    disabled={!dspControlsEnabled}
                    onShowHelp={showHelp}
                    helpText={
                      'Selects the final highlight tone curve.\n\n' +
                      'Standard: Crisp direct sRGB contrast.\n' +
                      'AgX: Filmic highlight rolloff curve that smoothly desaturates bright peaks like cinema film without neon clipping.'
                    }
                    choices={[
                      {
                        id: 'standard',
                        label: 'Standard',
                        hint: 'Direct linear/sRGB tone mapping with crisp digital contrast.',
                      },
                      {
                        id: 'agx',
                        label: 'AgX',
                        hint: 'Filmic highlight rolloff — prevents clipped neon/sky highlights.',
                      },
                    ]}
                    onChange={(m) => updateConfig('tone_transform', m)}
                  />
                  {config.tone_transform === 'agx' && (
                    <LabeledSlider
                      label="AgX look punch"
                      value={config.agx_punch}
                      defaultValue={DEFAULTS.agx_punch}
                      min={0.6}
                      max={1.5}
                      step={0.05}
                      isFloat
                      hint="Tunes filmic midtone contrast and color punch inside AgX."
                      helpText="Below 1.0 softens contrast for pastel/vintage looks; above 1.1 adds cinematic punch."
                      onShowHelp={showHelp}
                      disabled={!dspControlsEnabled}
                      onChange={(v) => updateConfig('agx_punch', v)}
                    />
                  )}
                  <SwitchToggle
                    label="Zero-DCE low-light AI (~67 KB)"
                    checked={zeroDceCached && config.enable_zero_dce}
                    hint="Deep curve network that illuminates dark night or backlit shots naturally."
                    helpText={
                      'Runs the lightweight Zero-DCE ONNX model in your browser to predict smooth pixel-wise illumination curves.\n\n' +
                      'Requires Zero-DCE weights cached locally (Download below or Import in Neural models).'
                    }
                    onShowHelp={showHelp}
                    disabled={isProcessing || !zeroDceCached}
                    onChange={(v) => {
                      if (!zeroDceCached) return;
                      updateConfig('enable_zero_dce', v);
                    }}
                  />
                  {!zeroDceCached ? (
                    <div className="m3-inline-action-row">
                      <span className="m3-field-note">
                        {inlineDlKey === 'zerodce'
                          ? `Downloading${inlineDlPct > 0 ? ` ${inlineDlPct}%` : '…'}`
                          : 'Download or import in Neural models'}
                      </span>
                      <div className="m3-inline-action-btns">
                        <button
                          type="button"
                          className="m3-model-help-btn"
                          aria-label="About Zero-DCE"
                          title="About Zero-DCE"
                          onClick={() => showModelHelp('zerodce')}
                        >
                          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                            <circle cx="12" cy="12" r="10" />
                            <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
                            <path d="M12 17h.01" />
                          </svg>
                        </button>
                        <button
                          type="button"
                          className="m3-btn m3-btn-tonal m3-model-import-btn"
                          disabled={isProcessing || inlineDlKey !== null}
                          title="Download Zero-DCE (~67 KB) to enable low-light curve enhancement"
                          onClick={() => void handleInlineModelDownload('zerodce')}
                        >
                          {inlineDlKey === 'zerodce' ? `${inlineDlPct}%` : 'Download'}
                        </button>
                      </div>
                    </div>
                  ) : (
                    config.enable_zero_dce && (
                      <LabeledSlider
                        label="Zero-DCE blend"
                        value={config.zero_dce_strength}
                        defaultValue={DEFAULTS.zero_dce_strength}
                        min={0.1}
                        max={1.0}
                        step={0.05}
                        isFloat
                        hint="Mixes AI low-light brightness lift against original shadows."
                        helpText="Lower values preserve natural night ambiance; higher values maximize shadow visibility."
                        onShowHelp={showHelp}
                        disabled={isProcessing}
                        onChange={(v) => updateConfig('zero_dce_strength', v)}
                      />
                    )
                  )}
                </ParameterCard>

                <ParameterCard
                  title="Perceptual color"
                  subtitle={`${config.color_space === 'okhsl' ? 'Okhsl' : config.color_space === 'jzazbz' ? 'JzAzBz' : 'Oklab'} & CAT16`}
                  helpText="Color grading in perceptually uniform color spaces paired with CIECAM16 CAT16 white balance."
                  onShowHelp={showHelp}
                >
                  <SegmentedOption<ColorSpaceMode>
                    label="Color space"
                    value={config.color_space}
                    disabled={!dspControlsEnabled}
                    onShowHelp={showHelp}
                    helpText={
                      'Perceptual space used for vibrance scaling.\n\n' +
                      'Oklab: Balanced everyday chroma boost with accurate skin and sky hues.\n' +
                      'Okhsl: Strictly preserves exact hue & perceptual lightness while enriching muted tones.\n' +
                      'JzAzBz: HDR-uniform perceptual space that prevents bright highlights or deep blues from shifting purple.'
                    }
                    choices={[
                      {
                        id: 'oklab',
                        label: 'Oklab',
                        hint: 'Balanced perceptual chroma boost with natural skin and sky fidelity.',
                      },
                      {
                        id: 'okhsl',
                        label: 'Okhsl',
                        hint: 'Hue- and lightness-locked saturation — avoids tinting portraits.',
                      },
                      {
                        id: 'jzazbz',
                        label: 'JzAzBz',
                        hint: 'HDR-uniform perceptual color — keeps bright skies & reds hue-true.',
                      },
                    ]}
                    onChange={(cs) => updateConfig('color_space', cs)}
                  />
                  <LabeledSlider
                    label="Perceptual vibrance"
                    value={config.vibrance_boost}
                    defaultValue={DEFAULTS.vibrance_boost}
                    min={1.0}
                    max={1.5}
                    step={0.05}
                    isFloat
                    hint="Boosts muted colors cleanly while protecting already-rich hues."
                    helpText="Selectively enriches pale colors without pushing skin tones or bright neon objects into clipping."
                    onShowHelp={showHelp}
                    disabled={!dspControlsEnabled}
                    onChange={(v) => updateConfig('vibrance_boost', v)}
                  />
                  <LabeledSlider
                    label="Color temperature"
                    value={config.color_temperature}
                    defaultValue={DEFAULTS.color_temperature}
                    min={-30}
                    max={30}
                    step={5}
                    hint="Shifts blue/amber white balance via CAT16 (- cooler blue, + warmer gold)."
                    helpText="Applies CIECAM16 CAT16 chromatic adaptation to remove cool indoor casts (+) or overly yellow casts (-)."
                    onShowHelp={showHelp}
                    disabled={!dspControlsEnabled}
                    onChange={(v) => updateConfig('color_temperature', v)}
                  />
                  <LabeledSlider
                    label="Green / magenta tint"
                    value={config.color_tint}
                    defaultValue={DEFAULTS.color_tint}
                    min={-30}
                    max={30}
                    step={5}
                    hint="Balances fluorescent green or magenta casts (- greener, + warmer magenta)."
                    helpText="Adjusts the perpendicular green–magenta axis in CAT16 white balance."
                    onShowHelp={showHelp}
                    disabled={!dspControlsEnabled}
                    onChange={(v) => updateConfig('color_tint', v)}
                  />
                </ParameterCard>
              </div>
            )}

            {/* TAB 5: PORTRAIT */}
            {activeTab === 'Portrait' && (
              <div className="m3-tab-stack">
                <ParameterCard
                  title="Portrait retouching"
                  subtitle="FGF skin & YuNet eyes"
                  helpText={
                    'Targeted portrait refinement.\n\n' +
                    'Combines mask-guided skin softening with optional YuNet ONNX facial landmark detection for natural eye sparkle.'
                  }
                  onShowHelp={showHelp}
                >
                  <LabeledSlider
                    label="Guided skin smoothing"
                    value={config.portrait_smooth}
                    defaultValue={DEFAULTS.portrait_smooth}
                    min={0}
                    max={100}
                    step={5}
                    hint="Softens skin blemishes via semantic masks while keeping hair and eyes crisp."
                    helpText={
                      'Detects skin regions in YCrCb and applies a Fast Guided Filter.\n\n' +
                      '25–45 gives natural pore softening; set to 0 for landscapes, art, or maximum sharpness.'
                    }
                    onShowHelp={showHelp}
                    disabled={isProcessing}
                    onChange={(v) => updateConfig('portrait_smooth', v)}
                  />
                  <LabeledSlider
                    label="Eye catchlight sharpness"
                    value={yunetCached ? config.eye_clarity : 1.0}
                    defaultValue={DEFAULTS.eye_clarity}
                    min={1.0}
                    max={2.0}
                    step={0.1}
                    isFloat
                    hint="Sharpens irises and catchlights on faces detected by YuNet ONNX."
                    helpText={
                      'Uses the cached YuNet face detector to locate eyes automatically and apply halo-free local contrast.\n\n' +
                      'Runs on photo portraits when YuNet is cached and Guided skin smoothing is above 0.'
                    }
                    onShowHelp={showHelp}
                    disabled={isProcessing || !yunetCached}
                    onChange={(v) => {
                      if (!yunetCached) return;
                      updateConfig('eye_clarity', v);
                    }}
                  />
                  {!yunetCached ? (
                    <div className="m3-inline-action-row">
                      <span className="m3-field-note">
                        {inlineDlKey === 'yunet'
                          ? `Downloading${inlineDlPct > 0 ? ` ${inlineDlPct}%` : '…'}`
                          : 'Download or import YuNet in Neural models'}
                      </span>
                      <div className="m3-inline-action-btns">
                        <button
                          type="button"
                          className="m3-model-help-btn"
                          aria-label="About YuNet Face"
                          title="About YuNet Face"
                          onClick={() => showModelHelp('yunet')}
                        >
                          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                            <circle cx="12" cy="12" r="10" />
                            <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
                            <path d="M12 17h.01" />
                          </svg>
                        </button>
                        <button
                          type="button"
                          className="m3-btn m3-btn-tonal m3-model-import-btn"
                          disabled={isProcessing || inlineDlKey !== null}
                          title="Download YuNet Face (~233 KB) to enable eye catchlight clarity"
                          onClick={() => void handleInlineModelDownload('yunet')}
                        >
                          {inlineDlKey === 'yunet' ? `${inlineDlPct}%` : 'Download'}
                        </button>
                      </div>
                    </div>
                  ) : (
                    config.portrait_smooth === 0 && (
                      <p className="m3-field-note">
                        Raise skin smoothing above 0 to activate automatic YuNet eye clarity.
                      </p>
                    )
                  )}
                </ParameterCard>
              </div>
            )}

            {/* TAB 6: BATCH */}
            {activeTab === 'Batch' && (
              <div className="m3-tab-stack">
                <BatchEnhanceCard
                  items={batchItems}
                  config={config}
                  presetLabel={presetLabel}
                  autoTuneEach={batchAutoTune}
                  anySrCached={anySrCached}
                  isAnyProcessing={isProcessing}
                  isZipping={isZipping}
                  onModeChange={(mode) => updateConfig('mode', mode)}
                  onAutoTuneEachChange={setBatchAutoTune}
                  onScaleChange={(scale) => updateConfig('scale', scale)}
                  onToggleMemoryGuard={(v) => updateConfig('enable_memory_guard', v)}
                  onMaxMegapixelsChange={(mp) => updateConfig('max_megapixels', mp)}
                  onFormatChange={(fmt) => updateConfig('output_format', fmt)}
                  onAddFiles={handleBatchAddFiles}
                  onShowHelp={showHelp}
                />
              </div>
            )}

            <footer className="m3-inspector-footer">
              <span>© 2026 Bary</span>
              <span aria-hidden="true">·</span>
              <a
                href="https://github.com/Barybht/purescale-web/blob/main/LICENSE"
                target="_blank"
                rel="noopener noreferrer"
              >
                MIT License
              </a>
              <span aria-hidden="true">·</span>
              <a
                href="https://github.com/Barybht/purescale-web"
                target="_blank"
                rel="noopener noreferrer"
              >
                GitHub
              </a>
            </footer>
          </div>
        </aside>

        {/* Stage viewport */}
        <main
          className={`m3-stage${isFullscreen ? ' fullscreen' : ''}`}
          role={isFullscreen ? 'dialog' : undefined}
          aria-modal={isFullscreen ? 'true' : undefined}
          aria-label={isFullscreen ? 'Full-screen image viewer' : undefined}
        >
          <InteractiveCanvas
            ref={canvasRef}
            origCanvas={showBatchStage ? null : origCanvas}
            enhCanvas={showBatchStage ? null : enhCanvas}
            viewMode={viewMode}
            splitPos={splitPos}
            theme={theme}
            onSplitChange={setSplitPos}
            onZoomChange={handleZoomChange}
            onFileDrop={loadFile}
            onFilesDrop={isBatchTab ? handleBatchAddFiles : undefined}
            isFullscreen={isFullscreen}
          >
            {!showBatchStage && origCanvas && isFullscreen && (
              <div className="m3-fullscreen-meta">
                <span className="m3-fullscreen-name">{fileName}</span>
                <span className="m3-fullscreen-dims">
                  {(viewMode === 'original' || !enhCanvas ? origCanvas : enhCanvas).width} ×{' '}
                  {(viewMode === 'original' || !enhCanvas ? origCanvas : enhCanvas).height}
                </span>
              </div>
            )}

            {isBatchTab && batchPreviewId && origCanvas && !isFullscreen && (
              <button
                type="button"
                className="m3-batch-back-btn"
                onClick={() => setBatchPreviewId(null)}
              >
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <polyline points="15 18 9 12 15 6" />
                </svg>
                Batch grid
              </button>
            )}

            {!showBatchStage && origCanvas && (
              <button
                type="button"
                className="m3-fullscreen-btn"
                aria-label={isFullscreen ? 'Exit full-screen viewer' : 'Open full-screen viewer'}
                title={isFullscreen ? 'Exit full-screen (Esc / V)' : 'Full-screen viewer (V)'}
                onClick={() => setIsFullscreen((v) => !v)}
              >
                {isFullscreen ? (
                  <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M8 3v3a2 2 0 0 1-2 2H3" />
                    <path d="M21 8h-3a2 2 0 0 1-2-2V3" />
                    <path d="M3 16h3a2 2 0 0 1 2 2v3" />
                    <path d="M16 21v-3a2 2 0 0 1 2-2h3" />
                  </svg>
                ) : (
                  <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                    <path d="M3 8V5a2 2 0 0 1 2-2h3" />
                    <path d="M16 3h3a2 2 0 0 1 2 2v3" />
                    <path d="M21 16v3a2 2 0 0 1-2 2h-3" />
                    <path d="M8 21H5a2 2 0 0 1-2-2v-3" />
                  </svg>
                )}
              </button>
            )}

            {showBatchStage && batchItems.length > 0 && (
              <div className="m3-batch-stage">
                <div className="m3-batch-stage-head">
                  <div className="m3-batch-stage-title-wrap">
                    <h2 className="m3-batch-stage-title">
                      {isBatchRunning
                        ? 'Enhancing batch'
                        : batchDoneCount === batchItems.length
                          ? 'Batch complete'
                          : `Batch queue (${batchItems.length})`}
                    </h2>
                    <span className="m3-batch-stage-meta">
                      {batchDoneCount}/{batchItems.length} done
                      {batchDoneCount > 0 ? ' · click any finished card to compare' : ' · drop more images anytime'}
                    </span>
                  </div>
                  {!isBatchRunning && (
                    <div className="m3-batch-stage-head-actions">
                      <div className="m3-batch-list-links">
                        {batchDoneCount > 0 && (
                          <button
                            type="button"
                            className="m3-batch-link-btn"
                            disabled={isProcessing || isZipping}
                            onClick={handleBatchClearDone}
                          >
                            Clear done
                          </button>
                        )}
                        <button
                          type="button"
                          className="m3-batch-link-btn"
                          disabled={isProcessing || isZipping}
                          onClick={handleBatchClearAll}
                        >
                          Clear all
                        </button>
                      </div>
                    </div>
                  )}
                </div>

                <div className="m3-batch-stage-grid">
                  {batchItems.map((item) => {
                    const isDone = item.status === 'done' && Boolean(item.outBlob);
                    const isRun = item.status === 'processing';
                    const isErr = item.status === 'error';
                    const isCancelled = item.status === 'cancelled';
                    const scaleRatio =
                      item.origW && item.outW && item.origW > 0 ? item.outW / item.origW : null;
                    const scaleLabel = scaleRatio !== null ? `${scaleRatio.toFixed(1)}×` : null;
                    const engineLabel = item.backendName
                      ? item.backendName.startsWith('Hybrid')
                        ? 'Hybrid'
                        : item.backendName === 'PureDSP'
                          ? 'PureDSP'
                          : 'Neural AI'
                      : null;
                    const formatLabel = (
                      item.outExt ||
                      item.file.name.split('.').pop() ||
                      ''
                    ).toUpperCase();
                    const timeLabel =
                      typeof item.latencyMs === 'number'
                        ? `${(item.latencyMs / 1000).toFixed(1)}s`
                        : null;
                    const statusLabel = isRun
                      ? `${Math.round(item.progress * 100)}%`
                      : isDone
                        ? 'Done'
                        : isErr
                          ? 'Error'
                          : isCancelled
                            ? 'Stopped'
                            : 'Queued';
                    const dimsLine =
                      item.origW && item.origH && item.outW && item.outH
                        ? `${item.origW}×${item.origH} → ${item.outW}×${item.outH}${scaleLabel ? ` · ${scaleLabel}` : ''}`
                        : [
                            item.origW && item.origH ? `${item.origW}×${item.origH}` : null,
                            formatBytes(item.file.size),
                            !isDone ? formatLabel || null : null,
                          ]
                            .filter(Boolean)
                            .join(' · ');
                    const metaLine = isDone
                      ? [
                          item.outBlob ? formatBytes(item.outBlob.size) : null,
                          formatLabel || null,
                          engineLabel,
                          item.styleTag || null,
                          timeLabel,
                        ]
                          .filter(Boolean)
                          .join(' · ')
                      : isRun
                        ? [
                            item.origW && item.origH ? `${item.origW}×${item.origH}` : null,
                            formatBytes(item.file.size),
                          ]
                            .filter(Boolean)
                            .join(' · ')
                        : isCancelled
                          ? 'Stopped before completion'
                          : 'Waiting in queue';

                    return (
                      <article
                        key={item.id}
                        className={`m3-batch-card status-${item.status}${isDone ? ' interactive' : ''}`}
                        onClick={isDone && !isZipping ? () => void handleBatchPreviewItem(item) : undefined}
                      >
                        <div className="m3-batch-card-media">
                          <img className="m3-batch-card-thumb" src={item.thumbUrl} alt={item.file.name} loading="lazy" />
                          {isRun && (
                            <div className="m3-batch-card-bar" aria-hidden="true">
                              <div
                                className="m3-batch-card-bar-fill"
                                style={{ width: `${Math.round(Math.max(0.04, Math.min(1, item.progress)) * 100)}%` }}
                              />
                            </div>
                          )}
                        </div>
                        <div className="m3-batch-card-body">
                          <div className="m3-batch-card-head">
                            <span className="m3-batch-item-name" title={item.file.name}>
                              {item.file.name}
                            </span>
                            <span className={`m3-batch-card-state status-${item.status}`}>
                              {statusLabel}
                            </span>
                          </div>
                          <div className="m3-batch-card-details">
                            {isErr ? (
                              <span className="m3-batch-card-error" title={item.error || 'Processing failed'}>
                                {item.error || 'Processing failed'}
                              </span>
                            ) : isRun ? (
                              <>
                                <span className="m3-batch-card-stage" title={item.stage || 'Enhancing…'}>
                                  {item.stage || 'Enhancing…'}
                                </span>
                                <span className="m3-batch-card-meta">{metaLine}</span>
                              </>
                            ) : (
                              <>
                                <span className="m3-batch-card-dims">{dimsLine}</span>
                                <span className="m3-batch-card-meta">{metaLine}</span>
                              </>
                            )}
                          </div>
                          <div className="m3-batch-card-actions" onClick={(e) => e.stopPropagation()}>
                            {isDone ? (
                              <>
                                <button
                                  type="button"
                                  className="m3-batch-action-btn"
                                  disabled={isZipping}
                                  title="Compare before and after in split viewer"
                                  onClick={() => void handleBatchPreviewItem(item)}
                                >
                                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                                    <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
                                    <circle cx="12" cy="12" r="3" />
                                  </svg>
                                  Compare
                                </button>
                                <button
                                  type="button"
                                  className="m3-batch-action-btn primary"
                                  disabled={isZipping}
                                  title="Save enhanced image"
                                  onClick={() => handleBatchDownloadItem(item)}
                                >
                                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                                    <polyline points="7 10 12 15 17 10" />
                                    <line x1="12" y1="15" x2="12" y2="3" />
                                  </svg>
                                  Save
                                </button>
                                <button
                                  type="button"
                                  className="m3-batch-icon-btn m3-batch-remove-btn"
                                  aria-label={`Remove ${item.file.name}`}
                                  title="Remove from queue"
                                  disabled={isZipping}
                                  onClick={() => handleBatchRemoveItem(item.id)}
                                >
                                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true">
                                    <line x1="18" y1="6" x2="6" y2="18" />
                                    <line x1="6" y1="6" x2="18" y2="18" />
                                  </svg>
                                </button>
                              </>
                            ) : (
                              <button
                                type="button"
                                className="m3-batch-action-btn subtle m3-batch-remove-btn"
                                aria-label={`Remove ${item.file.name}`}
                                title="Remove from queue"
                                disabled={isRun || isZipping}
                                onClick={() => handleBatchRemoveItem(item.id)}
                              >
                                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true">
                                  <line x1="18" y1="6" x2="6" y2="18" />
                                  <line x1="6" y1="6" x2="18" y2="18" />
                                </svg>
                                Remove
                              </button>
                            )}
                          </div>
                        </div>
                      </article>
                    );
                  })}
                </div>
              </div>
            )}

            {((showBatchStage && batchItems.length === 0) || (!showBatchStage && !origCanvas)) && (
              <div className="m3-empty-overlay">
                <div className="m3-empty-card">
                  <div className="m3-empty-icon" aria-hidden="true">
                    {isBatchTab ? (
                      <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <rect x="3" y="7" width="14" height="14" rx="3" />
                        <path d="M7 7V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2h-2" />
                      </svg>
                    ) : (
                      <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <rect x="3" y="3" width="18" height="18" rx="4" />
                        <circle cx="8.5" cy="8.5" r="1.5" />
                        <polyline points="21 15 16 10 5 21" />
                      </svg>
                    )}
                  </div>
                  {isBatchTab ? (
                    <>
                      <h2 className="m3-empty-title">Drop images for batch</h2>
                      <p className="m3-empty-desc">
                        Drag multiple photos here or pick from the Batch panel to enhance them together.
                      </p>
                    </>
                  ) : (
                    <>
                      <h2 className="m3-empty-title">Drop an image to begin</h2>
                      <p className="m3-empty-desc">
                        Supports PNG, JPEG, WebP, BMP, and TIFF.
                      </p>
                      <button
                        type="button"
                        className="m3-btn m3-btn-sm m3-btn-filled"
                        onClick={openFileDialog}
                      >
                        Open image
                      </button>
                    </>
                  )}
                </div>
              </div>
            )}

          </InteractiveCanvas>

          {/* Viewport Toolbar (floating over canvas on desktop, docked below canvas on mobile) */}
          {!showBatchStage && origCanvas && (
            <div className="m3-floating-toolbar" role="toolbar" aria-label="Viewport controls">
              <div className="m3-connected-group m3-toolbar-group">
                {VIEW_MODES.map((m) => {
                  const needsEnhanced = !enhCanvas && m.value !== 'original';
                  return (
                    <button
                      key={m.value}
                      type="button"
                      disabled={needsEnhanced}
                      title={needsEnhanced ? 'Enhance image to compare' : undefined}
                      className={`m3-seg-btn${viewMode === m.value ? ' active' : ''}`}
                      onClick={() => setViewMode(m.value)}
                    >
                      {m.label}
                    </button>
                  );
                })}
              </div>

              {viewMode === 'split' && enhCanvas && (
                <>
                  <div className="m3-toolbar-divider" />
                  <button
                    type="button"
                    className="m3-split-inline"
                    title="Drag horizontally to adjust split, or double-click to center at 50%"
                    onPointerDown={(e) => {
                      if (e.pointerType === 'mouse' && e.button !== 0) return;
                      e.preventDefault();
                      splitScrubCleanupRef.current?.();
                      const pointerId = e.pointerId;
                      const startX = e.clientX;
                      const startSplit = splitPos;
                      const onMove = (ev: PointerEvent) => {
                        if (ev.pointerId !== pointerId) return;
                        const dx = ev.clientX - startX;
                        setSplitPos(Math.max(0, Math.min(1, startSplit + dx / 120)));
                      };
                      const cleanup = (ev?: PointerEvent) => {
                        if (ev && ev.pointerId !== pointerId) return;
                        window.removeEventListener('pointermove', onMove);
                        window.removeEventListener('pointerup', cleanup);
                        window.removeEventListener('pointercancel', cleanup);
                        splitScrubCleanupRef.current = null;
                      };
                      window.addEventListener('pointermove', onMove);
                      window.addEventListener('pointerup', cleanup);
                      window.addEventListener('pointercancel', cleanup);
                      splitScrubCleanupRef.current = () => cleanup();
                    }}
                    onDoubleClick={() => setSplitPos(0.5)}
                  >
                    <svg className="m3-split-icon" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true">
                      <line x1="12" y1="3" x2="12" y2="21" />
                      <polyline points="8 8 4 12 8 16" />
                      <polyline points="16 8 20 12 16 16" />
                    </svg>
                    <span className="m3-split-inline-label">{splitPct}%</span>
                  </button>
                </>
              )}

              <div className="m3-toolbar-divider" />

              <div className="m3-toolbar-zoom">
                <button
                  type="button"
                  className="m3-icon-btn m3-toolbar-zoom-step"
                  aria-label="Zoom out"
                  title="Zoom out (-)"
                  onClick={() => canvasRef.current?.zoomStep(0.85)}
                >
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true">
                    <line x1="5" y1="12" x2="19" y2="12" />
                  </svg>
                </button>
                <span className="m3-zoom-pct">{zoomText}</span>
                <button
                  type="button"
                  className="m3-icon-btn m3-toolbar-zoom-step"
                  aria-label="Zoom in"
                  title="Zoom in (+)"
                  onClick={() => canvasRef.current?.zoomStep(1.15)}
                >
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden="true">
                    <line x1="12" y1="5" x2="12" y2="19" />
                    <line x1="5" y1="12" x2="19" y2="12" />
                  </svg>
                </button>
                <button
                  type="button"
                  className="m3-btn m3-btn-sm m3-btn-tonal m3-toolbar-btn"
                  title="Zoom to 100% (1)"
                  onClick={() => canvasRef.current?.zoom100()}
                >
                  1:1
                </button>
                <button
                  type="button"
                  className="m3-btn m3-btn-sm m3-btn-tonal m3-toolbar-btn"
                  title="Fit image to viewport (F)"
                  onClick={() => canvasRef.current?.fitToWindow()}
                >
                  Fit
                </button>
              </div>
            </div>
          )}

          <footer className="m3-stage-footer">
            <span className="m3-status-text">{statusText}</span>
            {showFooterProgress ? (
              <div className="m3-progress-wrap" aria-live="polite">
                <div className="m3-progress-track" aria-hidden="true">
                  <div className="m3-progress-fill" style={{ width: `${footerProgressPct}%` }} />
                </div>
                <span className="m3-progress-pct">{footerProgressPct}%</span>
              </div>
            ) : (
              <div className="m3-stage-hints" aria-hidden="true">
                <span>
                  <kbd className="m3-kbd">Space</kbd>compare
                </span>
                <span>
                  <kbd className="m3-kbd">F</kbd>fit
                </span>
                <span>
                  <kbd className="m3-kbd">Ctrl+E</kbd>enhance
                </span>
              </div>
            )}
          </footer>
        </main>
      </div>

      {/* Help / confirm dialog */}
      {helpModal && (
        <div className="m3-modal-backdrop" onClick={() => setHelpModal(null)}>
          <div className="m3-modal" role="dialog" aria-modal="true" aria-labelledby="m3-modal-heading" onClick={(e) => e.stopPropagation()}>
            <h3 id="m3-modal-heading" className="m3-modal-title">
              {helpModal.title}
            </h3>
            <p className="m3-modal-body">{helpModal.text}</p>
            <div className="m3-modal-actions">
              <button type="button" className="m3-btn m3-btn-sm m3-btn-filled" onClick={() => setHelpModal(null)}>
                Got it
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
