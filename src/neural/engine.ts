import type * as ort from 'onnxruntime-web/webgpu';
import { clamp, reflect101, resizeRGB, resizeRGBLanczos4, RGBBuffer, yieldToUI } from '../dsp/utils';
import { AnimeSrModel, MangaSrModel, PhotoSrModel, SrStyle } from '../types/purescale';
import {
  downloadModel,
  formatBytes,
  getCachedModelBytes,
  MODEL_REGISTRY,
  ModelKey,
} from './models';

export type NeuralProvider = 'webgpu' | 'wasm';

interface CachedSession {
  session: ort.InferenceSession;
  provider: NeuralProvider;
  sessionId: number;
  workerGen: number;
}

interface WorkerInitResult {
  sessionId: number;
  provider: NeuralProvider;
  inputNames: string[];
  outputNames: string[];
  sawTransientGpuError: boolean;
  permanentlyFailedGpu: boolean;
}

interface WorkerOutputMap {
  [name: string]: {
    type: string;
    dims: number[];
    buffer: ArrayBuffer;
  };
}

interface PendingWorkerCall {
  resolve: (value: unknown) => void;
  reject: (err: Error) => void;
  onProgress?: (stage: string, ratio: number) => void;
  cleanup: () => void;
}

interface WorkerRunOptions {
  shouldCancel?: () => boolean;
  timeoutMs?: number;
}

interface WorkerSessionHandle {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  readonly __sessionId: number;
  readonly __workerGen: number;
  run: (
    feeds: ort.InferenceSession.FeedsType,
    runOpts?: WorkerRunOptions
  ) => Promise<ort.InferenceSession.OnnxValueMapType>;
  release: () => Promise<void>;
}

interface MinimalNavigatorGPU {
  requestAdapter: (options?: {
    powerPreference?: 'low-power' | 'high-performance';
  }) => Promise<unknown | null>;
}

const MAX_SR_SESSIONS = 1;
const UTILITY_MODELS = new Set<ModelKey>(['yunet', 'zerodce']);
const WEBGPU_OPT_ALL_TIMEOUT_MS = 18_000;
const WEBGPU_OPT_DISABLED_TIMEOUT_MS = 12_000;
const WASM_INIT_TIMEOUT_MS = 30_000;
const WEBGPU_RUN_TIMEOUT_MS = 45_000;
const WASM_RUN_TIMEOUT_MS = 120_000;
const CANCEL_POLL_MS = 150;

const sessionCache = new Map<ModelKey, CachedSession>();
const inFlightSessions = new Map<string, Promise<CachedSession>>();
const webgpuFailedModels = new Set<ModelKey>();
const webgpuTileOverrides = new Map<ModelKey, number>();

let ortWorker: Worker | null = null;
let workerGen = 0;
let nextRequestId = 1;
const pendingCalls = new Map<number, PendingWorkerCall>();
let workerOpQueue: Promise<void> = Promise.resolve();

function withWorkerLock<T>(fn: () => Promise<T>): Promise<T> {
  const next = workerOpQueue.then(fn, fn);
  workerOpQueue = next.then(
    () => undefined,
    () => undefined
  );
  return next;
}

function getNavigatorGPU(): MinimalNavigatorGPU | null {
  if (typeof navigator === 'undefined') return null;
  const nav = navigator as Navigator & { gpu?: MinimalNavigatorGPU };
  return nav.gpu ?? null;
}

function isErrorCancelled(err: unknown, shouldCancel?: () => boolean): boolean {
  return Boolean(shouldCancel?.()) || (err instanceof Error && err.message === 'Cancelled');
}

function getErrorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function isTransientWebGPUError(err: unknown): boolean {
  const msg = getErrorMessage(err).toLowerCase();
  return (
    msg.includes('device is lost') ||
    msg.includes('device lost') ||
    msg.includes('webgpu device') ||
    msg.includes('another webgpu ep') ||
    msg.includes('out of memory') ||
    msg.includes('gpuoutofmemory') ||
    msg.includes('oom') ||
    msg.includes('destroyed') ||
    msg.includes('internal error') ||
    msg.includes('failed to allocate') ||
    msg.includes('failed to create buffer') ||
    msg.includes('maxstoragebufferbindingsize') ||
    msg.includes('maxbuffersize')
  );
}

function isDeviceLostError(err: unknown): boolean {
  const msg = getErrorMessage(err).toLowerCase();
  return msg.includes('device is lost') || msg.includes('device lost') || msg.includes('destroyed');
}

function isWorkerTimeoutError(err: unknown): boolean {
  return err instanceof Error && err.message.includes('timed out');
}

function isShapeMismatchError(err: unknown): boolean {
  const msg = getErrorMessage(err).toLowerCase();
  return (
    msg.includes('shape mismatch') ||
    msg.includes('re-use buffer') ||
    msg.includes('dim_param')
  );
}

function rejectAllPending(reason: Error) {
  for (const [id, call] of [...pendingCalls.entries()]) {
    pendingCalls.delete(id);
    call.cleanup();
    call.reject(reason);
  }
}

function terminateWorker(reason: string) {
  workerGen++;
  const prev = ortWorker;
  ortWorker = null;
  sessionCache.clear();
  if (prev) {
    try {
      prev.terminate();
    } catch {
      // Ignore terminate errors.
    }
  }
  rejectAllPending(new Error(reason));
}

/**
 * Immediately terminates the active ONNX Web Worker so clicking Cancel
 * aborts an in-flight model initialization or inference tile right away.
 */
export function abortActiveNeuralWork() {
  if (ortWorker || pendingCalls.size > 0) {
    inFlightSessions.clear();
    terminateWorker('Cancelled');
  }
}

function ensureWorker(): Worker {
  if (ortWorker) return ortWorker;

  const w = new Worker(new URL('./ortWorker.ts', import.meta.url), { type: 'module' });
  const myGen = workerGen;

  w.onmessage = (event: MessageEvent) => {
    if (myGen !== workerGen || ortWorker !== w) return;
    const msg = event.data as
      | { id: number; type: 'progress'; stage: string; ratio: number }
      | { id: number; type: 'ok'; result: unknown }
      | { id: number; type: 'error'; message: string; isTransient?: boolean; isDeviceLost?: boolean };
    if (!msg || typeof msg.id !== 'number') return;

    const call = pendingCalls.get(msg.id);
    if (!call) return;

    if (msg.type === 'progress') {
      call.onProgress?.(msg.stage, msg.ratio);
      return;
    }

    pendingCalls.delete(msg.id);
    call.cleanup();

    if (msg.type === 'ok') {
      call.resolve(msg.result);
    } else {
      call.reject(new Error(msg.message || 'Neural worker error'));
    }
  };

  w.onerror = (ev) => {
    if (myGen !== workerGen || ortWorker !== w) return;
    console.error('ONNX worker crashed:', ev);
    terminateWorker(ev.message || 'ONNX worker crashed');
  };

  w.onmessageerror = () => {
    if (myGen !== workerGen || ortWorker !== w) return;
    terminateWorker('ONNX worker message serialization error');
  };

  ortWorker = w;
  return w;
}

function callWorker<T>(
  payload: Record<string, unknown>,
  opts: {
    transfer?: Transferable[];
    onProgress?: (stage: string, ratio: number) => void;
    shouldCancel?: () => boolean;
    timeoutMs?: number;
    terminateOnCancelOrTimeout?: boolean;
  } = {}
): Promise<T> {
  if (opts.shouldCancel?.()) {
    return Promise.reject(new Error('Cancelled'));
  }

  const w = ensureWorker();
  const id = nextRequestId++;

  return new Promise<T>((resolve, reject) => {
    let settled = false;
    let cancelTimer: number | null = null;
    let timeoutTimer: number | null = null;
    let tickTimer: number | null = null;
    let lastStage = '';
    let lastRatio = 0.96;
    const startMs = Date.now();

    const cleanup = () => {
      if (cancelTimer !== null) {
        globalThis.clearInterval(cancelTimer);
        cancelTimer = null;
      }
      if (timeoutTimer !== null) {
        globalThis.clearTimeout(timeoutTimer);
        timeoutTimer = null;
      }
      if (tickTimer !== null) {
        globalThis.clearInterval(tickTimer);
        tickTimer = null;
      }
    };

    const failAndMaybeTerminate = (err: Error, reason: string) => {
      if (settled) return;
      settled = true;
      pendingCalls.delete(id);
      cleanup();
      if (opts.terminateOnCancelOrTimeout) {
        terminateWorker(reason);
      }
      reject(err);
    };

    if (opts.shouldCancel) {
      cancelTimer = globalThis.setInterval(() => {
        if (opts.shouldCancel?.()) {
          failAndMaybeTerminate(new Error('Cancelled'), 'Cancelled');
        }
      }, CANCEL_POLL_MS) as unknown as number;
    }

    if (opts.timeoutMs && opts.timeoutMs > 0) {
      timeoutTimer = globalThis.setTimeout(() => {
        failAndMaybeTerminate(
          new Error(`Initialization timed out after ${Math.round(opts.timeoutMs! / 1000)}s.`),
          'Initialization timed out'
        );
      }, opts.timeoutMs) as unknown as number;
    }

    if (opts.onProgress && opts.timeoutMs && opts.timeoutMs > 0) {
      tickTimer = globalThis.setInterval(() => {
        if (!settled && lastStage) {
          const secs = Math.floor((Date.now() - startMs) / 1000);
          if (secs >= 2) {
            opts.onProgress?.(`${lastStage} (${secs}s)`, lastRatio);
          }
        }
      }, 1000) as unknown as number;
    }

    pendingCalls.set(id, {
      resolve: (value) => {
        if (settled) return;
        settled = true;
        resolve(value as T);
      },
      reject: (err) => {
        if (settled) return;
        settled = true;
        reject(err);
      },
      onProgress: (stage, ratio) => {
        lastStage = stage;
        lastRatio = ratio;
        opts.onProgress?.(stage, ratio);
      },
      cleanup,
    });

    try {
      if (opts.transfer && opts.transfer.length > 0) {
        w.postMessage({ ...payload, id }, opts.transfer);
      } else {
        w.postMessage({ ...payload, id });
      }
    } catch (err) {
      failAndMaybeTerminate(
        err instanceof Error ? err : new Error(String(err)),
        'Worker postMessage failed'
      );
    }
  });
}

function serializeFeeds(feeds: ort.InferenceSession.FeedsType): {
  serialized: Array<{ name: string; type: string; dims: number[]; buffer: ArrayBuffer }>;
  transfers: Transferable[];
} {
  const serialized: Array<{ name: string; type: string; dims: number[]; buffer: ArrayBuffer }> = [];
  const transfers: Transferable[] = [];

  for (const name of Object.keys(feeds)) {
    const tensor = feeds[name];
    if (!tensor) continue;
    const raw = tensor.data;
    let buffer: ArrayBuffer;
    if (ArrayBuffer.isView(raw)) {
      const copy = new Uint8Array(raw.byteLength);
      copy.set(new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength));
      buffer = copy.buffer;
    } else {
      buffer = new ArrayBuffer(0);
    }
    serialized.push({
      name,
      type: tensor.type || 'float32',
      dims: tensor.dims.map((d) => Number(d)),
      buffer,
    });
    transfers.push(buffer);
  }

  return { serialized, transfers };
}

function wrapWorkerOutputs(raw: WorkerOutputMap): ort.InferenceSession.OnnxValueMapType {
  const wrapped: Record<string, unknown> = {};
  for (const name of Object.keys(raw)) {
    const entry = raw[name];
    const data =
      entry.type === 'int32'
        ? new Int32Array(entry.buffer)
        : entry.type === 'uint8'
          ? new Uint8Array(entry.buffer)
          : entry.type === 'float64'
            ? new Float64Array(entry.buffer)
            : new Float32Array(entry.buffer);
    wrapped[name] = {
      type: entry.type,
      dims: entry.dims,
      data,
      dispose: () => undefined,
    };
  }
  return wrapped as ort.InferenceSession.OnnxValueMapType;
}

function createWorkerSessionHandle(
  sessionId: number,
  myWorkerGen: number,
  inputNames: string[],
  outputNames: string[]
): ort.InferenceSession {
  const handle: WorkerSessionHandle = {
    inputNames,
    outputNames,
    __sessionId: sessionId,
    __workerGen: myWorkerGen,
    run: async (feeds, runOpts) => {
      if (myWorkerGen !== workerGen) {
        throw new Error('Cancelled');
      }
      const { serialized, transfers } = serializeFeeds(feeds);
      const raw = await callWorker<WorkerOutputMap>(
        {
          type: 'runSession',
          sessionId,
          feeds: serialized,
        },
        {
          transfer: transfers,
          shouldCancel: runOpts?.shouldCancel,
          timeoutMs: runOpts?.timeoutMs,
          terminateOnCancelOrTimeout: true,
        }
      );
      return wrapWorkerOutputs(raw);
    },
    release: async () => {
      if (myWorkerGen !== workerGen || !ortWorker) return;
      await callWorker({ type: 'releaseSession', sessionId }).catch(() => undefined);
    },
  };
  return handle as unknown as ort.InferenceSession;
}

export async function resetWebGPUDevice(): Promise<void> {
  sessionCache.clear();
  webgpuFailedModels.clear();
  webgpuTileOverrides.clear();
  if (!ortWorker) return;
  await withWorkerLock(async () => {
    if (!ortWorker) return;
    await callWorker({ type: 'resetDevice' }).catch(() => {
      terminateWorker('WebGPU device reset');
    });
  });
}

export async function detectWebGPU(): Promise<boolean> {
  const gpu = getNavigatorGPU();
  if (!gpu) return false;
  try {
    let adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      adapter = await gpu.requestAdapter();
    }
    return adapter !== null;
  } catch {
    return false;
  }
}

export function invalidateNeuralSession(key?: ModelKey) {
  if (key) {
    sessionCache.delete(key);
    webgpuFailedModels.delete(key);
    webgpuTileOverrides.delete(key);
    if (ortWorker) {
      void withWorkerLock(async () => {
        if (!ortWorker) return;
        await callWorker({ type: 'releaseByKey', key }).catch(() => undefined);
      });
    }
  } else {
    sessionCache.clear();
    webgpuFailedModels.clear();
    webgpuTileOverrides.clear();
    if (ortWorker) {
      void withWorkerLock(async () => {
        if (!ortWorker) return;
        await callWorker({ type: 'releaseByKey' }).catch(() => undefined);
      });
    }
  }
}

export function markWebGPUFailedForModel(key: ModelKey, opts: { permanent?: boolean } = {}) {
  if (opts.permanent !== false) {
    webgpuFailedModels.add(key);
  }
  const prev = sessionCache.get(key);
  if (prev && prev.provider === 'webgpu') {
    sessionCache.delete(key);
    if (ortWorker && prev.workerGen === workerGen) {
      void withWorkerLock(async () => {
        if (!ortWorker || prev.workerGen !== workerGen) return;
        await callWorker({ type: 'releaseSession', sessionId: prev.sessionId }).catch(
          () => undefined
        );
      });
    }
  }
}

export async function ensureModelSession(
  key: ModelKey,
  opts: {
    onProgress?: (stage: string, ratio: number) => void;
    forceDownload?: boolean;
    allowDownload?: boolean;
    forceWasm?: boolean;
    skipCache?: boolean;
    shouldCancel?: () => boolean;
  } = {}
): Promise<CachedSession> {
  if (opts.shouldCancel?.()) throw new Error('Cancelled');

  if (!opts.forceDownload && !opts.skipCache) {
    const cached = sessionCache.get(key);
    if (cached && cached.workerGen === workerGen && ortWorker) {
      const wantsGpuUpgrade =
        !opts.forceWasm &&
        cached.provider === 'wasm' &&
        !webgpuFailedModels.has(key) &&
        (await detectWebGPU());
      const matchesRequested = !(opts.forceWasm && cached.provider === 'webgpu');
      if (matchesRequested && !wantsGpuUpgrade) {
        // Touch for LRU recency
        sessionCache.delete(key);
        sessionCache.set(key, cached);
        return cached;
      }
    } else if (cached) {
      sessionCache.delete(key);
    }
  }

  const flightKey = `${key}:${opts.forceWasm ? 'wasm' : 'auto'}:${opts.forceDownload ? 'dl' : 'cache'}`;
  const inFlight = inFlightSessions.get(flightKey);
  if (inFlight && !opts.skipCache) return inFlight;

  const task = (async (): Promise<CachedSession> => {
    const spec = MODEL_REGISTRY[key];
    let bytes = opts.forceDownload ? null : await getCachedModelBytes(key);

    if (opts.shouldCancel?.()) throw new Error('Cancelled');

    if (!bytes) {
      if (opts.allowDownload === false) {
        throw new Error(`${spec.label} is not cached locally. Download or import it first.`);
      }
      opts.onProgress?.(`Downloading ${spec.label} (${formatBytes(spec.approxBytes)})…`, 0.02);
      bytes = await downloadModel(key, (ratio, loaded, total) => {
        opts.onProgress?.(
          `Downloading ${spec.label} (${formatBytes(loaded)} / ${formatBytes(total)})…`,
          ratio
        );
      });
    }

    if (opts.shouldCancel?.()) throw new Error('Cancelled');

    const skipGpu = Boolean(opts.forceWasm || webgpuFailedModels.has(key));
    const useSimpleCache = Boolean(spec.fixedTileSize) || key === 'yunet';
    const tryWebGPU = !skipGpu;

    return withWorkerLock(async (): Promise<CachedSession> => {
      if (opts.shouldCancel?.()) throw new Error('Cancelled');

      if (!opts.forceDownload && !opts.skipCache) {
        const existing = sessionCache.get(key);
        if (existing && existing.workerGen === workerGen && ortWorker) {
          const validProvider = opts.forceWasm
            ? existing.provider === 'wasm'
            : existing.provider === 'webgpu';
          if (validProvider) {
            return existing;
          }
        }
      }

      const attemptInit = async (attempt: {
        forceWasm: boolean;
        skipGpu: boolean;
        skipCache: boolean;
        optLevels?: Array<'all' | 'basic' | 'disabled'>;
        timeoutMs: number;
        consumeBytes?: boolean;
      }): Promise<{ initRes: WorkerInitResult; runGen: number }> => {
        const sourceBytes = bytes;
        if (!sourceBytes) {
          throw new Error(`Model buffer unavailable for ${spec.label}.`);
        }
        const sendBytes = attempt.consumeBytes ? sourceBytes : sourceBytes.slice(0);
        if (attempt.consumeBytes) {
          bytes = null;
        }
        const runGen = workerGen;
        const initRes = await callWorker<WorkerInitResult>(
          {
            type: 'initSession',
            key,
            isUtility: UTILITY_MODELS.has(key),
            label: spec.label,
            modelName: spec.modelName,
            useSimpleCache,
            modelBytes: sendBytes,
            forceWasm: attempt.forceWasm,
            skipGpu: attempt.skipGpu,
            skipCache: attempt.skipCache,
            maxSrSessions: MAX_SR_SESSIONS,
            optLevels: attempt.optLevels,
          },
          {
            transfer: [sendBytes],
            onProgress: opts.onProgress,
            shouldCancel: opts.shouldCancel,
            timeoutMs: attempt.timeoutMs,
            terminateOnCancelOrTimeout: true,
          }
        );
        return { initRes, runGen };
      };

      const registerSession = (initRes: WorkerInitResult, runGen: number): CachedSession => {
        bytes = null;
        if (initRes.permanentlyFailedGpu) {
          webgpuFailedModels.add(key);
        } else if (initRes.provider === 'webgpu') {
          webgpuFailedModels.delete(key);
        }
        const entry: CachedSession = {
          session: createWorkerSessionHandle(
            initRes.sessionId,
            runGen,
            initRes.inputNames,
            initRes.outputNames
          ),
          provider: initRes.provider,
          sessionId: initRes.sessionId,
          workerGen: runGen,
        };
        if (!UTILITY_MODELS.has(key)) {
          const srKeys = [...sessionCache.keys()].filter(
            (k) => !UTILITY_MODELS.has(k) && k !== key
          );
          while (srKeys.length > Math.max(0, MAX_SR_SESSIONS - 1)) {
            const oldest = srKeys.shift();
            if (oldest) sessionCache.delete(oldest);
          }
        }
        sessionCache.delete(key);
        sessionCache.set(key, entry);
        return entry;
      };

      if (!tryWebGPU) {
        const { initRes, runGen } = await attemptInit({
          forceWasm: true,
          skipGpu: true,
          skipCache: Boolean(opts.skipCache),
          timeoutMs: WASM_INIT_TIMEOUT_MS,
          consumeBytes: true,
        });
        return registerSession(initRes, runGen);
      }

      try {
        const { initRes, runGen } = await attemptInit({
          forceWasm: false,
          skipGpu: false,
          skipCache: Boolean(opts.skipCache),
          optLevels: ['all'],
          timeoutMs: WEBGPU_OPT_ALL_TIMEOUT_MS,
        });
        return registerSession(initRes, runGen);
      } catch (err) {
        if (isErrorCancelled(err, opts.shouldCancel)) {
          bytes = null;
          throw new Error('Cancelled');
        }
        console.warn(`${spec.label} WebGPU (opt=all) failed or timed out, trying safe mode:`, err);
        if (opts.shouldCancel?.()) {
          bytes = null;
          throw new Error('Cancelled');
        }

        // Retry WebGPU once with graph optimizations disabled (handles slow/stalled optimization on large graphs)
        opts.onProgress?.(`Retrying ${spec.label} on WEBGPU (safe mode)…`, 0.96);
        try {
          const { initRes, runGen } = await attemptInit({
            forceWasm: false,
            skipGpu: false,
            skipCache: true,
            optLevels: ['disabled'],
            timeoutMs: WEBGPU_OPT_DISABLED_TIMEOUT_MS,
          });
          return registerSession(initRes, runGen);
        } catch (safeErr) {
          if (isErrorCancelled(safeErr, opts.shouldCancel)) {
            bytes = null;
            throw new Error('Cancelled');
          }
          console.warn(`${spec.label} WebGPU safe mode failed or timed out, switching to WASM:`, safeErr);
          if (!isTransientWebGPUError(safeErr) || isWorkerTimeoutError(safeErr)) {
            webgpuFailedModels.add(key);
          }
          opts.onProgress?.(`WebGPU stalled — switching ${spec.label} to WASM…`, 0.96);
          const { initRes, runGen } = await attemptInit({
            forceWasm: true,
            skipGpu: true,
            skipCache: true,
            timeoutMs: WASM_INIT_TIMEOUT_MS,
            consumeBytes: true,
          });
          return registerSession(initRes, runGen);
        }
      }
    });
  })();

  if (!opts.skipCache) {
    inFlightSessions.set(flightKey, task);
  }
  try {
    return await task;
  } finally {
    if (!opts.skipCache && inFlightSessions.get(flightKey) === task) {
      inFlightSessions.delete(flightKey);
    }
  }
}

export async function runSessionSerialized<T>(
  session: ort.InferenceSession,
  feeds: ort.InferenceSession.FeedsType,
  consume: (outputs: ort.InferenceSession.OnnxValueMapType) => T,
  runOpts?: WorkerRunOptions
): Promise<T> {
  return withWorkerLock(async () => {
    if (runOpts?.shouldCancel?.()) throw new Error('Cancelled');
    let outputs: ort.InferenceSession.OnnxValueMapType | null = null;
    try {
      const handle = session as unknown as Partial<WorkerSessionHandle>;
      if (typeof handle.__sessionId === 'number' && typeof handle.run === 'function') {
        outputs = await handle.run(feeds, runOpts);
      } else {
        outputs = await session.run(feeds);
      }
      return consume(outputs);
    } finally {
      if (outputs) {
        for (const k of Object.keys(outputs)) {
          try {
            outputs[k].dispose();
          } catch {
            // Ignore dispose errors on lost devices.
          }
        }
      }
    }
  });
}

export async function runWithWebGPURecovery<T>(
  key: ModelKey,
  opts: {
    onProgress?: (stage: string, ratio: number) => void;
    shouldCancel?: () => boolean;
  },
  runOnce: (session: ort.InferenceSession, provider: NeuralProvider) => Promise<T>
): Promise<{ result: T; provider: NeuralProvider }> {
  const spec = MODEL_REGISTRY[key];
  let { session, provider } = await ensureModelSession(key, {
    onProgress: opts.onProgress,
    allowDownload: false,
    shouldCancel: opts.shouldCancel,
  });

  if (opts.shouldCancel?.()) throw new Error('Cancelled');

  try {
    return { result: await runOnce(session, provider), provider };
  } catch (err) {
    if (isErrorCancelled(err, opts.shouldCancel)) throw err;
    if (provider !== 'webgpu') throw err;

    if (isDeviceLostError(err) || isTransientWebGPUError(err)) {
      console.warn(`${spec.label} WebGPU error, recreating GPU device and retrying:`, err);
      await resetWebGPUDevice();
      try {
        ({ session, provider } = await ensureModelSession(key, {
          onProgress: opts.onProgress,
          allowDownload: false,
          skipCache: true,
          shouldCancel: opts.shouldCancel,
        }));
        if (opts.shouldCancel?.()) throw new Error('Cancelled');
        if (provider === 'webgpu') {
          return { result: await runOnce(session, provider), provider };
        }
      } catch (retryErr) {
        if (isErrorCancelled(retryErr, opts.shouldCancel)) throw retryErr;
        console.warn(`${spec.label} WebGPU retry failed, falling back to WASM:`, retryErr);
      }
    } else {
      console.warn(`${spec.label} WebGPU execution failed, retrying on WASM:`, err);
      markWebGPUFailedForModel(key, { permanent: true });
    }

    ({ session, provider } = await ensureModelSession(key, {
      onProgress: opts.onProgress,
      allowDownload: false,
      forceWasm: true,
      shouldCancel: opts.shouldCancel,
    }));
    if (opts.shouldCancel?.()) throw new Error('Cancelled');
    return { result: await runOnce(session, provider), provider };
  }
}

function makeFeatherWeight(
  tileH: number,
  tileW: number,
  topOv: number,
  bottomOv: number,
  leftOv: number,
  rightOv: number
): Float32Array {
  const w = new Float32Array(tileH * tileW);
  for (let y = 0; y < tileH; y++) {
    let wy = 1.0;
    if (topOv > 0 && y < topOv) {
      wy = 0.5 - 0.5 * Math.cos((Math.PI * (y + 0.5)) / topOv);
    } else if (bottomOv > 0 && y >= tileH - bottomOv) {
      const d = tileH - 1 - y;
      wy = 0.5 - 0.5 * Math.cos((Math.PI * (d + 0.5)) / bottomOv);
    }
    const row = y * tileW;
    for (let x = 0; x < tileW; x++) {
      let wx = 1.0;
      if (leftOv > 0 && x < leftOv) {
        wx = 0.5 - 0.5 * Math.cos((Math.PI * (x + 0.5)) / leftOv);
      } else if (rightOv > 0 && x >= tileW - rightOv) {
        const d = tileW - 1 - x;
        wx = 0.5 - 0.5 * Math.cos((Math.PI * (d + 0.5)) / rightOv);
      }
      w[row + x] = Math.max(1e-4, wx * wy);
    }
  }
  return w;
}

export interface NeuralSuperResOptions {
  style: SrStyle;
  photoModel?: PhotoSrModel;
  animeModel?: AnimeSrModel;
  mangaModel?: MangaSrModel;
  targetScale: number;
  enableFast2x: boolean;
  onProgress?: (stage: string, ratio: number) => void;
  shouldCancel?: () => boolean;
}

export interface NeuralSuperResResult {
  rgb: RGBBuffer;
  provider: NeuralProvider;
  modelName: string;
  nativeScale: number;
}

function resolveSrModelKey(
  style: SrStyle,
  photoModel?: PhotoSrModel,
  animeModel?: AnimeSrModel,
  mangaModel?: MangaSrModel
): ModelKey {
  if (style === 'manga') {
    return mangaModel === 'mangajanai4x' ? 'manga4x' : 'manga';
  }
  if (style === 'anime') {
    return animeModel === 'animesharp2x' ? 'animesharp2x' : 'anime';
  }
  switch (photoModel) {
    case 'span':
      return 'span';
    case 'nomos4x':
      return 'nomos4x';
    case 'ultrasharp':
      return 'ultrasharp';
    case 'realplksr':
      return 'realplksr';
    case 'span2x':
      return 'span2x';
    case 'nomos2x':
      return 'nomos2x';
    default:
      return 'photo';
  }
}

async function executeSuperResTiles(
  src: RGBBuffer,
  key: ModelKey,
  session: ort.InferenceSession,
  provider: NeuralProvider,
  opts: NeuralSuperResOptions,
  tileSizeOverride?: number
): Promise<{ rgb: RGBBuffer; nativeScale: number }> {
  const spec = MODEL_REGISTRY[key];
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  const fixedSize = spec.fixedTileSize;
  const padMultiple = spec.padMultiple ?? 1;
  const maxTile =
    fixedSize ??
    tileSizeOverride ??
    (provider === 'webgpu'
      ? (webgpuTileOverrides.get(key) ?? spec.maxTile?.webgpu ?? 160)
      : (spec.maxTile?.wasm ?? 128));
  const overlap = fixedSize ? 24 : Math.min(16, Math.floor(maxTile / 6));
  const step = Math.max(32, maxTile - overlap * 2);

  const tilesX = Math.max(1, Math.ceil((src.w - overlap * 2) / step));
  const tilesY = Math.max(1, Math.ceil((src.h - overlap * 2) / step));
  const totalTiles = tilesX * tilesY;

  let nativeScale = spec.nativeScale || 4;
  let accum: Float32Array | null = null;
  let weightSum: Float32Array | null = null;
  let outW = 0;
  let outH = 0;
  let reusableChw: Float32Array | null = null;
  const featherCache = new Map<string, Float32Array>();

  let tileIdx = 0;
  for (let ty = 0; ty < tilesY; ty++) {
    const y0 = Math.max(0, Math.min(src.h - 1, ty * step));
    const y1 = ty === tilesY - 1 ? src.h : Math.min(src.h, y0 + maxTile);
    const tileH = y1 - y0;
    const topOv = ty > 0 ? Math.min(overlap, Math.floor(tileH / 3)) : 0;
    const bottomOv = ty < tilesY - 1 ? Math.min(overlap, Math.floor(tileH / 3)) : 0;

    for (let tx = 0; tx < tilesX; tx++) {
      if (opts.shouldCancel?.()) {
        throw new Error('Cancelled');
      }
      const x0 = Math.max(0, Math.min(src.w - 1, tx * step));
      const x1 = tx === tilesX - 1 ? src.w : Math.min(src.w, x0 + maxTile);
      const tileW = x1 - x0;
      const leftOv = tx > 0 ? Math.min(overlap, Math.floor(tileW / 3)) : 0;
      const rightOv = tx < tilesX - 1 ? Math.min(overlap, Math.floor(tileW / 3)) : 0;

      const feedH = fixedSize ?? Math.ceil(tileH / padMultiple) * padMultiple;
      const feedW = fixedSize ?? Math.ceil(tileW / padMultiple) * padMultiple;
      const planeSize = feedH * feedW;
      const neededLen = 3 * planeSize;
      if (!reusableChw || reusableChw.length !== neededLen) {
        reusableChw = new Float32Array(neededLen);
      }
      const chw = reusableChw;
      for (let py = 0; py < feedH; py++) {
        const sy = y0 + (py < tileH ? py : reflect101(py, tileH));
        const srcRow = sy * src.w;
        const dstRow = py * feedW;
        for (let px = 0; px < feedW; px++) {
          const sx = x0 + (px < tileW ? px : reflect101(px, tileW));
          const sIdx = (srcRow + sx) * 3;
          const dIdx = dstRow + px;
          chw[dIdx] = src.data[sIdx] / 255.0;
          chw[planeSize + dIdx] = src.data[sIdx + 1] / 255.0;
          chw[planeSize * 2 + dIdx] = src.data[sIdx + 2] / 255.0;
        }
      }

      const inputTensor = {
        type: 'float32',
        dims: [1, 3, feedH, feedW],
        data: chw,
        dispose: () => undefined,
      } as unknown as ort.Tensor;

      await runSessionSerialized(
        session,
        { [inputName]: inputTensor },
        (results) => {
          const outTensor = results[outputName];
          const outDims = outTensor.dims;
          const rawOutH = Number(outDims[2]);
          const rawOutW = Number(outDims[3]);
          const outData = outTensor.data as Float32Array;

          if (!accum || !weightSum) {
            nativeScale = Math.max(1, Math.round(rawOutH / feedH));
            outW = src.w * nativeScale;
            outH = src.h * nativeScale;
            accum = new Float32Array(outW * outH * 3);
            weightSum = new Float32Array(outW * outH);
          }

          const validOutH = Math.min(rawOutH, tileH * nativeScale);
          const validOutW = Math.min(rawOutW, tileW * nativeScale);
          const outPlane = rawOutH * rawOutW;
          const fKey = `${validOutH}x${validOutW}:${topOv},${bottomOv},${leftOv},${rightOv}`;
          let fw = featherCache.get(fKey);
          if (!fw) {
            fw = makeFeatherWeight(
              validOutH,
              validOutW,
              topOv * nativeScale,
              bottomOv * nativeScale,
              leftOv * nativeScale,
              rightOv * nativeScale
            );
            featherCache.set(fKey, fw);
          }

          const oy0 = y0 * nativeScale;
          const ox0 = x0 * nativeScale;
          for (let py = 0; py < validOutH; py++) {
            const dy = oy0 + py;
            if (dy >= outH) continue;
            const dstRow = dy * outW;
            const srcRow = py * rawOutW;
            const fwRow = py * validOutW;
            for (let px = 0; px < validOutW; px++) {
              const dx = ox0 + px;
              if (dx >= outW) continue;
              const localIdx = srcRow + px;
              const wt = fw[fwRow + px];
              const globalIdx = dstRow + dx;
              weightSum[globalIdx] += wt;
              const g3 = globalIdx * 3;
              accum[g3] += clamp(outData[localIdx], 0, 1) * 255.0 * wt;
              accum[g3 + 1] += clamp(outData[outPlane + localIdx], 0, 1) * 255.0 * wt;
              accum[g3 + 2] += clamp(outData[outPlane * 2 + localIdx], 0, 1) * 255.0 * wt;
            }
          }
        },
        {
          shouldCancel: opts.shouldCancel,
          timeoutMs: provider === 'webgpu' ? WEBGPU_RUN_TIMEOUT_MS : WASM_RUN_TIMEOUT_MS,
        }
      );

      tileIdx++;
      opts.onProgress?.(
        `Neural SR (${spec.label} · ${provider.toUpperCase()}) tile ${tileIdx}/${totalTiles}`,
        tileIdx / totalTiles
      );
      await yieldToUI();
    }
  }

  if (!accum || !weightSum) {
    throw new Error('Neural super-resolution produced no output.');
  }

  const outAccum: Float32Array = accum;
  const outWeights: Float32Array = weightSum;
  const n = outW * outH;
  for (let i = 0; i < n; i++) {
    const inv = outWeights[i] > 0 ? 1.0 / outWeights[i] : 1.0;
    const d = i * 3;
    outAccum[d] = clamp(outAccum[d] * inv, 0, 255);
    outAccum[d + 1] = clamp(outAccum[d + 1] * inv, 0, 255);
    outAccum[d + 2] = clamp(outAccum[d + 2] * inv, 0, 255);
  }

  return { rgb: { w: outW, h: outH, data: outAccum }, nativeScale };
}

function getWebGUTileCandidates(key: ModelKey): (number | undefined)[] {
  const spec = MODEL_REGISTRY[key];
  if (spec.fixedTileSize) return [spec.fixedTileSize];
  const padMultiple = spec.padMultiple ?? 1;
  const start = webgpuTileOverrides.get(key) ?? spec.maxTile?.webgpu ?? 160;
  return [start, 128, 96, 64]
    .map((t) => Math.max(64, Math.floor(t / padMultiple) * padMultiple))
    .filter((t, idx, arr) => t <= start && arr.indexOf(t) === idx);
}

export async function runNeuralSuperRes(
  input: RGBBuffer,
  opts: NeuralSuperResOptions
): Promise<NeuralSuperResResult> {
  const key = resolveSrModelKey(opts.style, opts.photoModel, opts.animeModel, opts.mangaModel);
  const spec = MODEL_REGISTRY[key];
  const destW = Math.max(1, Math.round(input.w * opts.targetScale));
  const destH = Math.max(1, Math.round(input.h * opts.targetScale));

  const useFast2x =
    (spec.nativeScale || 4) >= 4 &&
    opts.enableFast2x &&
    opts.targetScale <= 2.05 &&
    input.w >= 64 &&
    input.h >= 64;
  const src: RGBBuffer = useFast2x
    ? resizeRGB(
        input,
        Math.max(16, Math.round(input.w * 0.5)),
        Math.max(16, Math.round(input.h * 0.5))
      )
    : input;

  const { result: srOut, provider } = await runWithWebGPURecovery(
    key,
    {
      onProgress: (stage, r) => opts.onProgress?.(stage, 0.05 + r * 0.25),
      shouldCancel: opts.shouldCancel,
    },
    async (session, activeProvider) => {
      if (activeProvider !== 'webgpu') {
        return executeSuperResTiles(src, key, session, activeProvider, opts);
      }
      const candidates = getWebGUTileCandidates(key);
      let lastErr: unknown = null;
      for (const tileSize of candidates) {
        try {
          const out = await executeSuperResTiles(
            src,
            key,
            session,
            activeProvider,
            opts,
            tileSize
          );
          if (tileSize && !spec.fixedTileSize && tileSize < (spec.maxTile?.webgpu ?? 160)) {
            webgpuTileOverrides.set(key, tileSize);
          }
          return out;
        } catch (err) {
          if (isErrorCancelled(err, opts.shouldCancel)) throw err;
          lastErr = err;
          if (isDeviceLostError(err) || isShapeMismatchError(err)) throw err;
          if (candidates.length > 1) {
            console.warn(
              `${spec.label} WebGPU tile ${tileSize}px failed, trying smaller tile:`,
              err
            );
          }
        }
      }
      throw lastErr;
    }
  );

  const finalRgb =
    srOut.rgb.w === destW && srOut.rgb.h === destH
      ? srOut.rgb
      : resizeRGBLanczos4(srOut.rgb, destW, destH);

  return {
    rgb: finalRgb,
    provider,
    modelName: spec.modelName,
    nativeScale: srOut.nativeScale,
  };
}

export interface ZeroDCEOptions {
  strength?: number;
  onProgress?: (stage: string, ratio: number) => void;
  shouldCancel?: () => boolean;
}

export async function runZeroDCELowLight(
  input: RGBBuffer,
  opts: ZeroDCEOptions = {}
): Promise<{ rgb: RGBBuffer; provider: NeuralProvider }> {
  const mix = clamp(opts.strength ?? 0.75, 0, 1);
  if (mix <= 0.01) return { rgb: input, provider: 'wasm' };

  const maxDim = 768;
  const scale = Math.min(1.0, maxDim / Math.max(input.w, input.h));
  const workW = Math.max(12, Math.round((input.w * scale) / 12) * 12);
  const workH = Math.max(12, Math.round((input.h * scale) / 12) * 12);
  const work =
    scale < 1.0 || workW !== input.w || workH !== input.h
      ? resizeRGB(input, workW, workH)
      : input;

  const plane = workW * workH;
  const chw = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    const s = i * 3;
    chw[i] = work.data[s] / 255.0;
    chw[plane + i] = work.data[s + 1] / 255.0;
    chw[plane * 2 + i] = work.data[s + 2] / 255.0;
  }

  const { result: enhancedWork, provider } = await runWithWebGPURecovery(
    'zerodce',
    {
      onProgress: opts.onProgress,
      shouldCancel: opts.shouldCancel,
    },
    async (sess) => {
      const inputName = sess.inputNames[0];
      const outputName = sess.outputNames[0];
      const inputTensor = {
        type: 'float32',
        dims: [1, 3, workH, workW],
        data: chw,
        dispose: () => undefined,
      } as unknown as ort.Tensor;

      return runSessionSerialized(
        sess,
        { [inputName]: inputTensor },
        (results) => {
          const outTensor = results[outputName];
          const outDims = outTensor.dims;
          const outC = Number(outDims[1] ?? 3);
          const outH = Number(outDims[2] ?? workH);
          const outW = Number(outDims[3] ?? workW);
          const outData = outTensor.data as Float32Array;
          const outPlane = outW * outH;

          if (outC === 24 && outW === workW && outH === workH) {
            const buf = new Float32Array(plane * 3);
            for (let i = 0; i < plane; i++) {
              let r = work.data[i * 3] / 255.0;
              let g = work.data[i * 3 + 1] / 255.0;
              let b = work.data[i * 3 + 2] / 255.0;
              for (let step = 0; step < 8; step++) {
                const base = step * 3 * outPlane;
                const ar = outData[base + i];
                const ag = outData[base + outPlane + i];
                const ab = outData[base + outPlane * 2 + i];
                r = r + ar * (r * r - r);
                g = g + ag * (g * g - g);
                b = b + ab * (b * b - b);
              }
              buf[i * 3] = clamp(r * 255.0, 0, 255);
              buf[i * 3 + 1] = clamp(g * 255.0, 0, 255);
              buf[i * 3 + 2] = clamp(b * 255.0, 0, 255);
            }
            return { w: workW, h: workH, data: buf };
          }

          const buf = new Float32Array(outPlane * 3);
          for (let i = 0; i < outPlane; i++) {
            buf[i * 3] = clamp(outData[i], 0, 1) * 255.0;
            buf[i * 3 + 1] = clamp(outData[outPlane + i], 0, 1) * 255.0;
            buf[i * 3 + 2] = clamp(outData[outPlane * 2 + i], 0, 1) * 255.0;
          }
          return { w: outW, h: outH, data: buf };
        },
        {
          shouldCancel: opts.shouldCancel,
          timeoutMs: WEBGPU_RUN_TIMEOUT_MS,
        }
      );
    }
  );

  const upscaled =
    enhancedWork.w === input.w && enhancedWork.h === input.h
      ? enhancedWork
      : resizeRGB(enhancedWork, input.w, input.h);

  const n = input.w * input.h;
  const blended = new Float32Array(n * 3);
  for (let i = 0; i < n * 3; i++) {
    blended[i] = clamp(mix * upscaled.data[i] + (1.0 - mix) * input.data[i], 0, 255);
  }
  return { rgb: { w: input.w, h: input.h, data: blended }, provider };
}
