export type ModelKey =
  | 'photo'
  | 'span'
  | 'nomos4x'
  | 'ultrasharp'
  | 'realplksr'
  | 'span2x'
  | 'nomos2x'
  | 'anime'
  | 'animesharp2x'
  | 'manga'
  | 'manga4x'
  | 'yunet'
  | 'zerodce';

export interface ModelSpec {
  key: ModelKey;
  label: string;
  modelName: string;
  localFile: string;
  task: string;
  description: string;
  bestFor: string;
  nativeScale: number;
  approxBytes: number;
  license: string;
  urls: string[];
  fixedTileSize?: number;
  padMultiple?: number;
  maxTile?: { webgpu: number; wasm: number };
}

export interface ModelStatus {
  key: ModelKey;
  cached: boolean;
  sizeBytes: number;
  source: 'downloaded' | 'local' | null;
  updatedAt: number | null;
}

interface StoredModelRecord {
  key: ModelKey;
  bytes: ArrayBuffer;
  sizeBytes: number;
  source: 'downloaded' | 'local';
  updatedAt: number;
}

interface StoredModelMeta {
  key: ModelKey;
  sizeBytes: number;
  source: 'downloaded' | 'local';
  updatedAt: number;
}

export const MODEL_REGISTRY: Record<ModelKey, ModelSpec> = {
  photo: {
    key: 'photo',
    label: 'Real-ESRGAN 4×',
    modelName: 'realesr-general-x4v3',
    localFile: 'realesr-general-x4v3.onnx',
    task: 'Super-resolution (photo 4×)',
    description:
      'General-purpose photographic 4× upscaler that removes mild compression noise while reconstructing sharp textures and clean edges.',
    bestFor: 'Everyday photos, portraits, and compressed web images.',
    nativeScale: 4,
    approxBytes: 4_866_417,
    license: 'BSD-3-Clause',
    maxTile: { webgpu: 192, wasm: 128 },
    urls: [
      'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx',
      'https://huggingface.co/openpixels-app/browser-models/resolve/main/realesr_general_x4v3.onnx',
    ],
  },
  span: {
    key: 'span',
    label: 'SPAN 4×',
    modelName: '4xPurePhoto-Span',
    localFile: '4xPurePhoto-Span.onnx',
    task: 'Fast photo super-resolution (4×)',
    description:
      'Ultra-compact Swift Parameter-free Attention Network tuned for crisp, natural photo detail with minimal memory and fast browser inference.',
    bestFor: 'Fast 4× photo upscaling on laptops, mobile, or CPU/WASM.',
    nativeScale: 4,
    approxBytes: 1_721_421,
    license: 'MIT',
    maxTile: { webgpu: 192, wasm: 128 },
    urls: [
      'https://huggingface.co/notaneimu/onnx-image-models/resolve/main/4xPurePhoto-Span.onnx',
    ],
  },
  nomos4x: {
    key: 'nomos4x',
    label: 'Nomos2 MoSR 4×',
    modelName: '4xNomos2_hq_mosr',
    localFile: '4xNomos2_hq_mosr_fp32.onnx',
    task: 'Modern photo super-resolution (4×)',
    description:
      'High-quality Multi-order Gated Aggregation (MoSR) upscaler balancing crisp natural textures, clean gradients, and fast inference.',
    bestFor: 'High-detail landscapes, portraits, and sharp 4× photography.',
    nativeScale: 4,
    approxBytes: 17_288_863,
    license: 'CC0-1.0',
    maxTile: { webgpu: 160, wasm: 96 },
    urls: [
      'https://huggingface.co/notaneimu/onnx-image-models/resolve/main/4xNomos2_hq_mosr_fp32.onnx',
    ],
  },
  ultrasharp: {
    key: 'ultrasharp',
    label: 'UltraSharp V2 4×',
    modelName: '4x-UltraSharpV2-Lite',
    localFile: '4x-UltraSharpV2_Lite_fp32_op17.onnx',
    task: 'Crisp detail & texture SR (4×)',
    description:
      'Next-generation UltraSharp V2 Lite network trained to clean compression artifacts, remove ringing halos, and sharpen fine textures across photos and renders.',
    bestFor: 'Textures, architecture, CGI renders, screenshots, and general photos.',
    nativeScale: 4,
    approxBytes: 29_911_078,
    license: 'CC-BY-NC-SA-4.0',
    maxTile: { webgpu: 160, wasm: 96 },
    urls: [
      'https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2_Lite_fp32_op17.onnx',
    ],
  },
  realplksr: {
    key: 'realplksr',
    label: 'RealPLKSR 4×',
    modelName: 'realplksr-x4',
    localFile: 'realplksr-x4.onnx',
    task: 'High-fidelity photo SR (4×, 256px tiles)',
    description:
      'Large-kernel restoration model that captures wider context to recover fine foliage, fabric, and architectural detail. Processes in fixed 256×256 reflect-padded tiles.',
    bestFor: 'High-resolution hero photos when maximum detail matters most (slower, larger download).',
    nativeScale: 4,
    approxBytes: 29_711_010,
    license: 'Apache-2.0',
    fixedTileSize: 256,
    urls: [
      'https://huggingface.co/darktable-org/upscale-realplksr-onnx/resolve/main/onnx/model_x4.onnx',
    ],
  },
  span2x: {
    key: 'span2x',
    label: 'SPAN 2×',
    modelName: '2x-spanx2-ch48',
    localFile: '2x-spanx2-ch48.onnx',
    task: 'Fast native 2× photo SR',
    description:
      'Ultra-lightweight 2× Swift Parameter-free Attention model engineered for fast native 2× doubling without excessive smoothing or hallucination.',
    bestFor: 'Quick native 2× enlargement of clean photos, UI assets, and mobile snapshots.',
    nativeScale: 2,
    approxBytes: 1_659_067,
    license: 'MIT',
    maxTile: { webgpu: 192, wasm: 128 },
    urls: [
      'https://huggingface.co/notaneimu/onnx-image-models/resolve/main/2x-spanx2-ch48.onnx',
    ],
  },
  nomos2x: {
    key: 'nomos2x',
    label: 'NomosUni 2×',
    modelName: '2xNomosUni_compact_otf',
    localFile: '2xNomosUni_compact_otf_medium.onnx',
    task: 'Native 2× photo & JPEG cleanup',
    description:
      'Compact universal 2× restoration network trained with on-the-fly degradation to clean mild blur and JPEG noise while doubling resolution naturally.',
    bestFor: 'Native 2× enhancement of compressed web photos and camera shots.',
    nativeScale: 2,
    approxBytes: 2_411_189,
    license: 'CC0-1.0',
    maxTile: { webgpu: 192, wasm: 128 },
    urls: [
      'https://huggingface.co/notaneimu/onnx-image-models/resolve/main/2xNomosUni_compact_otf_medium.onnx',
    ],
  },
  anime: {
    key: 'anime',
    label: 'Anime 4×',
    modelName: 'realesr-animevideov3-x4',
    localFile: 'RealESR-AnimeVideo-v3_x4.onnx',
    task: 'Super-resolution (anime 4×)',
    description:
      'Specialized 4× upscaler trained for flat color regions, crisp ink linework, and cel-shaded gradients without adding photographic grain or ringing.',
    bestFor: 'Anime, illustrations, digital art, and vector-like graphics at 4×.',
    nativeScale: 4,
    approxBytes: 2_495_473,
    license: 'BSD-3-Clause',
    maxTile: { webgpu: 192, wasm: 128 },
    urls: [
      'https://huggingface.co/tidus2102/Real-ESRGAN/resolve/main/RealESR-AnimeVideo-v3_x4.onnx',
      'https://huggingface.co/openpixels-app/browser-models/resolve/main/realesrgan_x4plus_anime_6b_w16.onnx',
    ],
  },
  animesharp2x: {
    key: 'animesharp2x',
    label: 'AnimeSharp V2 2×',
    modelName: '2x-AnimeSharpV2-MoSR',
    localFile: '2x-AnimeSharpV2_MoSR_Sharp_fp32.onnx',
    task: 'Crisp native 2× anime SR',
    description:
      'High-clarity 2× MoSR model tuned to sharpen cel-shaded outlines, paint strokes, and artwork while keeping gradients clean.',
    bestFor: 'Native 2× scaling of anime stills, digital paintings, and color comics.',
    nativeScale: 2,
    approxBytes: 17_402_275,
    license: 'CC-BY-NC-SA-4.0',
    maxTile: { webgpu: 160, wasm: 96 },
    urls: [
      'https://huggingface.co/Kim2091/AnimeSharpV2/resolve/main/2x-AnimeSharpV2_MoSR_Sharp_fp32.onnx',
    ],
  },
  manga: {
    key: 'manga',
    label: 'MangaJaNai 2×',
    modelName: '2x_MangaJaNai_1400p_V1',
    localFile: '2x_MangaJaNai_1400p_V1_ESRGAN_70k.onnx',
    task: 'Manga & screentone SR (2×)',
    description:
      'Dedicated ESRGAN model trained specifically on digital manga to upscale crisp black/white ink lines, Japanese/English speech bubbles, and halftone screentones at 2×.',
    bestFor: 'Digital manga pages, black-and-white comics, and halftone screentones at 2×.',
    nativeScale: 2,
    approxBytes: 67_191_396,
    license: 'CC-BY-NC-4.0',
    padMultiple: 2,
    maxTile: { webgpu: 128, wasm: 96 },
    urls: [
      'https://huggingface.co/haesslerian/MangaJaNai_V1_ONNX/resolve/main/2x_MangaJaNai_1400p_V1_ESRGAN_70k.onnx',
    ],
  },
  manga4x: {
    key: 'manga4x',
    label: 'MangaJaNai 4×',
    modelName: '4x_MangaJaNai_1400p_V1',
    localFile: '4x_MangaJaNai_1400p_V1_ESRGAN_105k.onnx',
    task: 'Manga & screentone SR (4×)',
    description:
      'Full 4× MangaJaNai ESRGAN model preserving razor-sharp monochrome ink strokes and clean halftone dot patterns on low-resolution scans.',
    bestFor: 'Low-res manga scans and small comic panels needing full 4× enlargement.',
    nativeScale: 4,
    approxBytes: 67_167_193,
    license: 'CC-BY-NC-4.0',
    maxTile: { webgpu: 128, wasm: 96 },
    urls: [
      'https://huggingface.co/haesslerian/MangaJaNai_V1_ONNX/resolve/main/4x_MangaJaNai_1400p_V1_ESRGAN_105k.onnx',
    ],
  },
  yunet: {
    key: 'yunet',
    label: 'YuNet Face',
    modelName: 'face_detection_yunet_2023mar',
    localFile: 'face_detection_yunet_2023mar.onnx',
    task: 'Face & eye landmarks (1×)',
    description:
      'Lightweight OpenCV face and 5-point landmark detector that locates eyes automatically during portrait retouching to boost eye catchlight clarity.',
    bestFor: 'Portraits when Guided Skin Smoothing is above 0.',
    nativeScale: 1,
    approxBytes: 232_589,
    license: 'Apache-2.0',
    urls: [
      'https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx',
    ],
  },
  zerodce: {
    key: 'zerodce',
    label: 'Zero-DCE',
    modelName: 'zero_dce',
    localFile: 'zero_dce.onnx',
    task: 'Low-light curve enhancement (1×)',
    description:
      'Tiny zero-reference deep curve estimation network (self-contained weights) that lifts dark, underexposed shadows smoothly while preserving color balance and avoiding blown highlights.',
    bestFor: 'Night scenes, backlit shots, and dimly lit indoor photos (enable in Color tab).',
    nativeScale: 1,
    approxBytes: 106_290,
    license: 'MIT',
    // Bundled self-contained single-file ONNX (upstream HF repo splits weights into zero_dce.onnx.data)
    urls: ['/models/zero_dce.onnx'],
  },
};

const DB_NAME = 'purescale-onnx-models';
const STORE_NAME = 'models';
const META_STORE_NAME = 'meta';
const DB_VERSION = 2;

const statusCache = new Map<ModelKey, ModelStatus>();
let dbPromise: Promise<IDBDatabase | null> | null = null;
let metaBackfilled = false;

function openDB(): Promise<IDBDatabase | null> {
  if (dbPromise) return dbPromise;
  dbPromise = new Promise<IDBDatabase | null>((resolve) => {
    if (typeof indexedDB === 'undefined') {
      dbPromise = null;
      resolve(null);
      return;
    }
    try {
      const req = indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME, { keyPath: 'key' });
        }
        if (!db.objectStoreNames.contains(META_STORE_NAME)) {
          db.createObjectStore(META_STORE_NAME, { keyPath: 'key' });
        }
      };
      req.onsuccess = () => {
        const db = req.result;
        db.onclose = () => {
          dbPromise = null;
        };
        db.onversionchange = () => {
          db.close();
          dbPromise = null;
        };
        resolve(db);
      };
      req.onerror = () => {
        dbPromise = null;
        resolve(null);
      };
    } catch {
      dbPromise = null;
      resolve(null);
    }
  });
  return dbPromise;
}

function isValidModelRecord(rec: StoredModelRecord | null): rec is StoredModelRecord {
  if (!rec || !rec.bytes || rec.bytes.byteLength < 10_000) return false;
  // Evict legacy broken 66 KB zero_dce.onnx stub that lacked external weights
  if (rec.key === 'zerodce' && rec.sizeBytes < 90_000) return false;
  // Reject accidentally cached HTML SPA fallback responses
  const head = new Uint8Array(rec.bytes, 0, Math.min(16, rec.bytes.byteLength));
  if (head[0] === 0x3c /* '<' */) return false;
  return true;
}

function isValidModelMeta(meta: StoredModelMeta | null): meta is StoredModelMeta {
  if (!meta || meta.sizeBytes < 10_000) return false;
  if (meta.key === 'zerodce' && meta.sizeBytes < 90_000) return false;
  return true;
}

function toCachedStatus(meta: StoredModelMeta): ModelStatus {
  return {
    key: meta.key,
    cached: true,
    sizeBytes: meta.sizeBytes,
    source: meta.source,
    updatedAt: meta.updatedAt,
  };
}

function toUncachedStatus(key: ModelKey): ModelStatus {
  return { key, cached: false, sizeBytes: 0, source: null, updatedAt: null };
}

async function backfillMissingMetaFromLegacyStore(db: IDBDatabase): Promise<void> {
  if (metaBackfilled) return;
  metaBackfilled = true;
  if (!db.objectStoreNames.contains(STORE_NAME) || !db.objectStoreNames.contains(META_STORE_NAME)) return;

  const existingKeys = new Set<ModelKey>();
  await new Promise<void>((resolve) => {
    try {
      const tx = db.transaction(META_STORE_NAME, 'readonly');
      const req = tx.objectStore(META_STORE_NAME).getAllKeys();
      req.onsuccess = () => {
        for (const k of (req.result as ModelKey[]) || []) existingKeys.add(k);
        resolve();
      };
      req.onerror = () => resolve();
    } catch {
      resolve();
    }
  });

  const modelKeys = await new Promise<ModelKey[]>((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).getAllKeys();
      req.onsuccess = () => resolve((req.result as ModelKey[]) || []);
      req.onerror = () => resolve([]);
    } catch {
      resolve([]);
    }
  });

  for (const key of modelKeys) {
    if (existingKeys.has(key)) continue;
    const rec = await idbGetBytesRecord(key);
    if (!rec) continue;
    const meta: StoredModelMeta = {
      key: rec.key,
      sizeBytes: rec.sizeBytes,
      source: rec.source,
      updatedAt: rec.updatedAt,
    };
    statusCache.set(key, toCachedStatus(meta));
    await new Promise<void>((resolve) => {
      try {
        const tx = db.transaction(META_STORE_NAME, 'readwrite');
        tx.objectStore(META_STORE_NAME).put(meta);
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      } catch {
        resolve();
      }
    });
  }
}

async function idbGetBytesRecord(key: ModelKey): Promise<StoredModelRecord | null> {
  const db = await openDB();
  if (!db) return null;
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const req = tx.objectStore(STORE_NAME).get(key);
      req.onsuccess = () => {
        const rec = (req.result as StoredModelRecord | undefined) ?? null;
        if (isValidModelRecord(rec)) {
          statusCache.set(
            key,
            toCachedStatus({
              key: rec.key,
              sizeBytes: rec.sizeBytes,
              source: rec.source,
              updatedAt: rec.updatedAt,
            })
          );
          resolve(rec);
        } else {
          statusCache.set(key, toUncachedStatus(key));
          resolve(null);
        }
      };
      req.onerror = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

async function idbGetMeta(key: ModelKey): Promise<StoredModelMeta | null> {
  const cachedStatus = statusCache.get(key);
  if (cachedStatus) {
    return cachedStatus.cached
      ? {
          key,
          sizeBytes: cachedStatus.sizeBytes,
          source: cachedStatus.source ?? 'downloaded',
          updatedAt: cachedStatus.updatedAt ?? Date.now(),
        }
      : null;
  }

  const db = await openDB();
  if (!db) return null;

  if (db.objectStoreNames.contains(META_STORE_NAME)) {
    const meta = await new Promise<StoredModelMeta | null>((resolve) => {
      try {
        const tx = db.transaction(META_STORE_NAME, 'readonly');
        const req = tx.objectStore(META_STORE_NAME).get(key);
        req.onsuccess = () => {
          const m = (req.result as StoredModelMeta | undefined) ?? null;
          resolve(isValidModelMeta(m) ? m : null);
        };
        req.onerror = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
    if (meta) {
      statusCache.set(key, toCachedStatus(meta));
      return meta;
    }
  }

  // Fallback check in case record exists in legacy v1 store
  const rec = await idbGetBytesRecord(key);
  if (rec) {
    return {
      key: rec.key,
      sizeBytes: rec.sizeBytes,
      source: rec.source,
      updatedAt: rec.updatedAt,
    };
  }
  statusCache.set(key, toUncachedStatus(key));
  return null;
}

async function idbPut(rec: StoredModelRecord): Promise<void> {
  const meta: StoredModelMeta = {
    key: rec.key,
    sizeBytes: rec.sizeBytes,
    source: rec.source,
    updatedAt: rec.updatedAt,
  };
  statusCache.set(rec.key, toCachedStatus(meta));
  const db = await openDB();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const storeNames = db.objectStoreNames.contains(META_STORE_NAME)
        ? [STORE_NAME, META_STORE_NAME]
        : [STORE_NAME];
      const tx = db.transaction(storeNames, 'readwrite');
      tx.objectStore(STORE_NAME).put(rec);
      if (db.objectStoreNames.contains(META_STORE_NAME)) {
        tx.objectStore(META_STORE_NAME).put(meta);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

async function idbDelete(key?: ModelKey): Promise<void> {
  if (key) statusCache.set(key, toUncachedStatus(key));
  else statusCache.clear();
  const db = await openDB();
  if (!db) return;
  return new Promise((resolve) => {
    try {
      const storeNames = db.objectStoreNames.contains(META_STORE_NAME)
        ? [STORE_NAME, META_STORE_NAME]
        : [STORE_NAME];
      const tx = db.transaction(storeNames, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      if (key) store.delete(key);
      else store.clear();
      if (db.objectStoreNames.contains(META_STORE_NAME)) {
        const metaStore = tx.objectStore(META_STORE_NAME);
        if (key) metaStore.delete(key);
        else metaStore.clear();
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch {
      resolve();
    }
  });
}

export function formatBytes(bytes: number): string {
  if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(1)} MB`;
  if (bytes >= 1_000) return `${Math.round(bytes / 1_000)} KB`;
  return `${bytes} B`;
}

export async function getModelStatus(key: ModelKey): Promise<ModelStatus> {
  const meta = await idbGetMeta(key);
  if (!meta) return toUncachedStatus(key);
  return toCachedStatus(meta);
}

export async function listModelStatuses(): Promise<Record<ModelKey, ModelStatus>> {
  const db = await openDB();
  if (db) {
    await backfillMissingMetaFromLegacyStore(db);
  }
  const keys = Object.keys(MODEL_REGISTRY) as ModelKey[];
  const entries = await Promise.all(keys.map(async (k) => [k, await getModelStatus(k)] as const));
  return Object.fromEntries(entries) as Record<ModelKey, ModelStatus>;
}

export async function getCachedModelBytes(key: ModelKey): Promise<ArrayBuffer | null> {
  const rec = await idbGetBytesRecord(key);
  return rec ? rec.bytes : null;
}

export async function saveLocalModel(key: ModelKey, file: File): Promise<ModelStatus> {
  const bytes = await file.arrayBuffer();
  if (bytes.byteLength < 1024) {
    throw new Error(`Invalid ONNX model file (${formatBytes(bytes.byteLength)}).`);
  }
  const rec: StoredModelRecord = {
    key,
    bytes,
    sizeBytes: bytes.byteLength,
    source: 'local',
    updatedAt: Date.now(),
  };
  await idbPut(rec);
  return {
    key,
    cached: true,
    sizeBytes: rec.sizeBytes,
    source: rec.source,
    updatedAt: rec.updatedAt,
  };
}

export async function clearModelCache(key?: ModelKey): Promise<void> {
  await idbDelete(key);
}

export async function downloadModel(
  key: ModelKey,
  onProgress?: (ratio: number, loaded: number, total: number) => void,
  signal?: AbortSignal
): Promise<ArrayBuffer> {
  const spec = MODEL_REGISTRY[key];

  // Zero-DCE is compact (106 KB) and self-contained via a lazy-loaded module so it works
  // even when hosting environments do not serve binary .onnx files from /models/.
  if (key === 'zerodce') {
    onProgress?.(0.2, 0, spec.approxBytes);
    const { getEmbeddedZeroDceBytes } = await import('./zeroDceEmbedded');
    const bytes = getEmbeddedZeroDceBytes();
    const rec: StoredModelRecord = {
      key,
      bytes,
      sizeBytes: bytes.byteLength,
      source: 'local',
      updatedAt: Date.now(),
    };
    await idbPut(rec);
    onProgress?.(1, bytes.byteLength, bytes.byteLength);
    return bytes;
  }

  const localFallbackUrl = `/models/${spec.localFile}`;
  const candidates = spec.urls.includes(localFallbackUrl)
    ? [...spec.urls]
    : [...spec.urls, localFallbackUrl];
  let lastErr: unknown = null;

  for (const url of candidates) {
    const isLocal = url.startsWith('/');
    try {
      const res = await fetch(url, isLocal ? { signal } : { signal, mode: 'cors' });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} from ${isLocal ? 'local bundle' : new URL(url).hostname}`);
      }
      const contentType = (res.headers.get('content-type') || '').toLowerCase();
      if (contentType.includes('text/html')) {
        throw new Error(`Unexpected HTML response from ${isLocal ? 'local bundle' : new URL(url).hostname}`);
      }
      const headerTotal = parseInt(res.headers.get('content-length') || '0', 10);
      const total = headerTotal > 0 ? headerTotal : spec.approxBytes;

      let bytes: ArrayBuffer;
      if (res.body) {
        const reader = res.body.getReader();
        const chunks: Uint8Array[] = [];
        let loaded = 0;
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            chunks.push(value);
            loaded += value.byteLength;
            onProgress?.(Math.min(0.99, loaded / Math.max(1, total)), loaded, total);
          }
        }
        const merged = new Uint8Array(loaded);
        let offset = 0;
        for (const chunk of chunks) {
          merged.set(chunk, offset);
          offset += chunk.byteLength;
        }
        bytes = merged.buffer;
      } else {
        bytes = await res.arrayBuffer();
      }

      if (bytes.byteLength < 10_000) {
        throw new Error('Downloaded file is unexpectedly small.');
      }
      const head = new Uint8Array(bytes, 0, Math.min(16, bytes.byteLength));
      if (head[0] === 0x3c /* '<' */) {
        throw new Error('Downloaded file is HTML instead of an ONNX model.');
      }

      const rec: StoredModelRecord = {
        key,
        bytes,
        sizeBytes: bytes.byteLength,
        source: isLocal ? 'local' : 'downloaded',
        updatedAt: Date.now(),
      };
      await idbPut(rec);
      onProgress?.(1, bytes.byteLength, bytes.byteLength);
      return bytes;
    } catch (err) {
      if (signal?.aborted) throw err;
      lastErr = err;
    }
  }

  throw new Error(
    `Failed to download ${spec.modelName}. Check your network connection or load a local .onnx file. (${
      lastErr instanceof Error ? lastErr.message : String(lastErr)
    })`
  );
}
