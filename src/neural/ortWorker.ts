import * as ort from 'onnxruntime-web/webgpu';

export type WorkerProvider = 'webgpu' | 'wasm';
export type GraphOptLevel = NonNullable<
  ort.InferenceSession.SessionOptions['graphOptimizationLevel']
>;

interface MinimalGPUAdapter {
  requestDevice: (descriptor?: Record<string, unknown>) => Promise<unknown>;
}

interface MinimalGPUDevice {
  lost?: Promise<{ reason?: string; message?: string }>;
  destroy?: () => void;
}

interface MinimalNavigatorGPU {
  requestAdapter: (options?: {
    powerPreference?: 'low-power' | 'high-performance';
  }) => Promise<MinimalGPUAdapter | null>;
}

interface WorkerSessionEntry {
  session: ort.InferenceSession;
  provider: WorkerProvider;
  key: string;
  isUtility: boolean;
}

type WorkerRequest =
  | { id: number; type: 'detectWebGPU' }
  | {
      id: number;
      type: 'initSession';
      key: string;
      isUtility: boolean;
      label: string;
      modelName: string;
      useSimpleCache: boolean;
      modelBytes: ArrayBuffer;
      forceWasm: boolean;
      skipGpu: boolean;
      skipCache: boolean;
      maxSrSessions: number;
      optLevels?: GraphOptLevel[];
    }
  | {
      id: number;
      type: 'runSession';
      sessionId: number;
      feeds: Array<{
        name: string;
        type: string;
        dims: number[];
        buffer: ArrayBuffer;
      }>;
    }
  | { id: number; type: 'releaseSession'; sessionId: number }
  | { id: number; type: 'releaseByKey'; key?: string }
  | { id: number; type: 'resetDevice' };

type WorkerResponse =
  | { id: number; type: 'progress'; stage: string; ratio: number }
  | { id: number; type: 'ok'; result: unknown }
  | { id: number; type: 'error'; message: string; isTransient: boolean; isDeviceLost: boolean };

const sessionsById = new Map<number, WorkerSessionEntry>();
const sessionIdByKey = new Map<string, number>();
const observedLostDevices = new WeakSet<object>();
let nextSessionId = 1;

let ortConfigured = false;
let ortQueue: Promise<void> = Promise.resolve();

function withOrtLock<T>(fn: () => Promise<T>): Promise<T> {
  const next = ortQueue.then(fn, fn);
  ortQueue = next.then(
    () => undefined,
    () => undefined
  );
  return next;
}

function getNavigatorGPU(): MinimalNavigatorGPU | null {
  if (typeof navigator === 'undefined') return null;
  const nav = navigator as unknown as { gpu?: MinimalNavigatorGPU };
  return nav.gpu ?? null;
}

function ensureOrtEnv() {
  if (ortConfigured) return;
  const origin = typeof self !== 'undefined' && self.location ? self.location.origin : '';
  ort.env.wasm.wasmPaths = origin ? `${origin}/ort/` : '/ort/';
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.webgpu.powerPreference = 'high-performance';
  ort.env.logLevel = 'error';
  ortConfigured = true;
}

function getErrorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function isTransientWebGPUError(err: unknown): boolean {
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

function observeOrtWebGPUDevice() {
  try {
    const dev = ort.env.webgpu.device as unknown as (MinimalGPUDevice & object) | undefined;
    if (!dev || typeof dev !== 'object' || observedLostDevices.has(dev)) return;
    if (!dev.lost || typeof dev.lost.then !== 'function') return;
    observedLostDevices.add(dev);
    void dev.lost.then((info) => {
      console.warn(
        `WebGPU device lost (${info?.reason || 'unknown'}): ${info?.message || 'recreating on next run'}`
      );
      for (const [id, entry] of [...sessionsById.entries()]) {
        if (entry.provider === 'webgpu') {
          deleteSessionById(id);
        }
      }
      if ((ort.env.webgpu.device as unknown) === dev) {
        ort.env.webgpu.device = undefined;
      }
    });
  } catch {
    // Ignore device observer errors.
  }
}

async function releaseSessionSafe(entry: WorkerSessionEntry | undefined): Promise<void> {
  if (!entry) return;
  try {
    await entry.session.release();
  } catch {
    // Ignore errors from already-released or device-lost sessions.
  }
}

function deleteSessionById(sessionId: number): WorkerSessionEntry | undefined {
  const entry = sessionsById.get(sessionId);
  if (!entry) return undefined;
  sessionsById.delete(sessionId);
  if (sessionIdByKey.get(entry.key) === sessionId) {
    sessionIdByKey.delete(entry.key);
  }
  return entry;
}

async function releaseAllWebGPUSessionsLocked(excludeKey?: string): Promise<void> {
  const toRelease: WorkerSessionEntry[] = [];
  for (const [id, entry] of [...sessionsById.entries()]) {
    if (entry.key !== excludeKey && entry.provider === 'webgpu') {
      const removed = deleteSessionById(id);
      if (removed) toRelease.push(removed);
    }
  }
  for (const entry of toRelease) {
    await releaseSessionSafe(entry);
  }
}

async function evictOldSrSessionsLocked(keepKey: string, maxSrSessions: number): Promise<void> {
  const srIds: number[] = [];
  for (const [id, entry] of sessionsById.entries()) {
    if (!entry.isUtility && entry.key !== keepKey) {
      srIds.push(id);
    }
  }
  const allowedOthers = Math.max(0, maxSrSessions - 1);
  while (srIds.length > allowedOthers) {
    const oldestId = srIds.shift();
    if (oldestId === undefined) continue;
    const evicted = deleteSessionById(oldestId);
    await releaseSessionSafe(evicted);
  }
}

async function detectWebGPU(): Promise<boolean> {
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

function readVarint(buf: Uint8Array, pos: number, end: number): [number, number] | null {
  let result = 0;
  let shift = 0;
  while (pos < end) {
    const byte = buf[pos++];
    result += (byte & 0x7f) * Math.pow(2, shift);
    if ((byte & 0x80) === 0) return [result, pos];
    shift += 7;
    if (shift > 53) return null;
  }
  return null;
}

function walkProtoFields(
  buf: Uint8Array,
  start: number,
  end: number,
  onLengthDelimited: (field: number, dataStart: number, dataEnd: number) => void
): boolean {
  let pos = start;
  while (pos < end) {
    const tagRes = readVarint(buf, pos, end);
    if (!tagRes) return false;
    const [tag, p1] = tagRes;
    pos = p1;
    const field = Math.floor(tag / 8);
    const wireType = tag & 7;
    if (wireType === 0) {
      const v = readVarint(buf, pos, end);
      if (!v) return false;
      pos = v[1];
    } else if (wireType === 1) {
      pos += 8;
    } else if (wireType === 2) {
      const lenRes = readVarint(buf, pos, end);
      if (!lenRes) return false;
      const [len, p2] = lenRes;
      if (p2 + len > end) return false;
      onLengthDelimited(field, p2, p2 + len);
      pos = p2 + len;
    } else if (wireType === 5) {
      pos += 4;
    } else {
      return false;
    }
    if (pos > end) return false;
  }
  return true;
}

function makeSameLengthDimParam(byteLen: number, dimIndex: number, used: Set<string>): string | null {
  if (byteLen <= 0) return null;
  const tag = dimIndex === 2 ? 'oh' : dimIndex === 3 ? 'ow' : `o${dimIndex}`;
  for (let n = 0; n < 100; n++) {
    const suffix = n === 0 ? '' : String(n);
    const base = tag + suffix;
    const candidate =
      base.length >= byteLen ? base.slice(0, byteLen) : base + '_'.repeat(byteLen - base.length);
    if (candidate.length === byteLen && !used.has(candidate)) {
      used.add(candidate);
      return candidate;
    }
  }
  return null;
}

/**
 * Several community SR ONNX exports (AnimeSharpV2, AnimeVideoV3, Nomos2 MoSR,
 * UltraSharpV2, MangaJaNai) mistakenly reuse the input's symbolic dim_param
 * names (e.g. "width", "height") on the 2x/4x larger output tensor. On WebGPU
 * (NHWC layout), ORT's buffer planner trusts those colliding names and crashes
 * OrtRun with: "Shape mismatch attempting to re-use buffer. {1,160,160,3} != {1,320,320,3}".
 *
 * This patches only graph.output[*].type.tensor_type.shape.dim[2..].dim_param
 * in-place with equal-length unique ASCII names (zero byte shifting, < 1 ms).
 */
function sanitizeCollidingOutputDimParams(modelBytes: Uint8Array, label: string): void {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  const inputSpatialParams = new Set<string>();
  const allParams = new Set<string>();
  const patchTargets: Array<{ start: number; end: number; dimIndex: number; orig: string }> = [];

  walkProtoFields(modelBytes, 0, modelBytes.length, (field, gStart, gEnd) => {
    if (field !== 7 /* ModelProto.graph */) return;

    // Pass 1: collect input dim_param names
    walkProtoFields(modelBytes, gStart, gEnd, (gf, fs, fe) => {
      if (gf !== 11 /* GraphProto.input */) return;
      walkProtoFields(modelBytes, fs, fe, (vf, vs, ve) => {
        if (vf !== 2 /* ValueInfoProto.type */) return;
        walkProtoFields(modelBytes, vs, ve, (tf, ts, te) => {
          if (tf !== 1 /* TypeProto.tensor_type */) return;
          walkProtoFields(modelBytes, ts, te, (sf, ss, se) => {
            if (sf !== 2 /* Tensor.shape */) return;
            let dimIdx = 0;
            walkProtoFields(modelBytes, ss, se, (df, ds, de) => {
              if (df !== 1 /* TensorShapeProto.dim */) return;
              const curIdx = dimIdx++;
              walkProtoFields(modelBytes, ds, de, (pf, ps, pe) => {
                if (pf !== 2 /* Dimension.dim_param */) return;
                const param = decoder.decode(modelBytes.subarray(ps, pe));
                allParams.add(param);
                if (curIdx >= 2) inputSpatialParams.add(param);
              });
            });
          });
        });
      });
    });

    if (inputSpatialParams.size === 0) return;

    // Pass 2: collect colliding spatial dim_param byte ranges in graph.output
    walkProtoFields(modelBytes, gStart, gEnd, (gf, fs, fe) => {
      if (gf !== 12 /* GraphProto.output */) return;
      walkProtoFields(modelBytes, fs, fe, (vf, vs, ve) => {
        if (vf !== 2 /* ValueInfoProto.type */) return;
        walkProtoFields(modelBytes, vs, ve, (tf, ts, te) => {
          if (tf !== 1 /* TypeProto.tensor_type */) return;
          walkProtoFields(modelBytes, ts, te, (sf, ss, se) => {
            if (sf !== 2 /* Tensor.shape */) return;
            let dimIdx = 0;
            walkProtoFields(modelBytes, ss, se, (df, ds, de) => {
              if (df !== 1 /* TensorShapeProto.dim */) return;
              const curIdx = dimIdx++;
              walkProtoFields(modelBytes, ds, de, (pf, ps, pe) => {
                if (pf !== 2 /* Dimension.dim_param */) return;
                const param = decoder.decode(modelBytes.subarray(ps, pe));
                allParams.add(param);
                if (curIdx >= 2 && inputSpatialParams.has(param)) {
                  patchTargets.push({ start: ps, end: pe, dimIndex: curIdx, orig: param });
                }
              });
            });
          });
        });
      });
    });
  });

  if (patchTargets.length === 0) return;

  const replacementMap = new Map<string, string>();
  const patched: string[] = [];
  for (const t of patchTargets) {
    const byteLen = t.end - t.start;
    let repl = replacementMap.get(t.orig);
    if (!repl) {
      repl = makeSameLengthDimParam(byteLen, t.dimIndex, allParams) ?? undefined;
      if (repl) replacementMap.set(t.orig, repl);
    }
    if (!repl) continue;
    const encoded = encoder.encode(repl);
    if (encoded.byteLength !== byteLen) continue;
    modelBytes.set(encoded, t.start);
    patched.push(`${t.orig}->${repl}`);
  }
  if (patched.length > 0) {
    console.info(`${label}: sanitized colliding ONNX output dim_params (${patched.join(', ')})`);
  }
}

async function createSessionForProviderLocked(
  modelBytes: Uint8Array,
  provider: WorkerProvider,
  graphOptimizationLevel: GraphOptLevel,
  useSimpleCache: boolean
): Promise<ort.InferenceSession> {
  let executionProviders: ort.InferenceSession.ExecutionProviderConfig[];

  if (provider === 'webgpu') {
    // Let ONNX Runtime create and manage its own WebGPU device with the exact
    // limits/features its native Dawn backend expects (avoids external-device wrapping stalls).
    const webgpuEp: ort.InferenceSession.WebGpuExecutionProviderOption = {
      name: 'webgpu',
      ...(useSimpleCache ? { storageBufferCacheMode: 'simple' } : {}),
    };
    executionProviders = [webgpuEp];
  } else {
    executionProviders = ['wasm'];
  }

  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders,
    graphOptimizationLevel,
    // Disable static memory-pattern buffer reuse so dynamic tile sizes and
    // NHWC upscaler outputs never trigger "Shape mismatch attempting to re-use buffer".
    enableMemPattern: false,
  });

  if (provider === 'webgpu') {
    observeOrtWebGPUDevice();
  }
  return session;
}

function post(msg: WorkerResponse, transfer?: Transferable[]) {
  const scope = self as unknown as {
    postMessage: (message: unknown, transfer?: Transferable[]) => void;
  };
  if (transfer && transfer.length > 0) {
    scope.postMessage(msg, transfer);
  } else {
    scope.postMessage(msg);
  }
}

function extractTypedArrayBuffer(data: unknown): {
  type: string;
  buffer: ArrayBuffer;
  transfer: ArrayBuffer | null;
} {
  if (ArrayBuffer.isView(data)) {
    const view = data as ArrayBufferView;
    const byteOffset = view.byteOffset;
    const byteLength = view.byteLength;
    const type =
      data instanceof Float32Array
        ? 'float32'
        : data instanceof Int32Array
          ? 'int32'
          : data instanceof Uint8Array
            ? 'uint8'
            : data instanceof Float64Array
              ? 'float64'
              : 'float32';
    const backing = view.buffer;
    if (byteOffset === 0 && byteLength === backing.byteLength && backing instanceof ArrayBuffer) {
      return { type, buffer: backing, transfer: backing };
    }
    const copy = new Uint8Array(byteLength);
    copy.set(new Uint8Array(backing, byteOffset, byteLength));
    return { type, buffer: copy.buffer, transfer: copy.buffer };
  }
  const empty = new ArrayBuffer(0);
  return { type: 'float32', buffer: empty, transfer: empty };
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    ensureOrtEnv();

    if (req.type === 'detectWebGPU') {
      const ok = await detectWebGPU();
      post({ id: req.id, type: 'ok', result: ok });
      return;
    }

    if (req.type === 'resetDevice') {
      await withOrtLock(async () => {
        await releaseAllWebGPUSessionsLocked();
        try {
          const dev = ort.env.webgpu.device as unknown as MinimalGPUDevice | undefined;
          ort.env.webgpu.device = undefined;
          dev?.destroy?.();
        } catch {
          // Ignore destroy errors on lost devices.
        }
      });
      post({ id: req.id, type: 'ok', result: true });
      return;
    }

    if (req.type === 'releaseSession') {
      await withOrtLock(async () => {
        const entry = deleteSessionById(req.sessionId);
        await releaseSessionSafe(entry);
      });
      post({ id: req.id, type: 'ok', result: true });
      return;
    }

    if (req.type === 'releaseByKey') {
      await withOrtLock(async () => {
        if (req.key) {
          const existingId = sessionIdByKey.get(req.key);
          if (existingId !== undefined) {
            const entry = deleteSessionById(existingId);
            await releaseSessionSafe(entry);
          }
        } else {
          const all = [...sessionsById.values()];
          sessionsById.clear();
          sessionIdByKey.clear();
          for (const entry of all) {
            await releaseSessionSafe(entry);
          }
        }
      });
      post({ id: req.id, type: 'ok', result: true });
      return;
    }

    if (req.type === 'initSession') {
      const modelBytes = new Uint8Array(req.modelBytes);
      if (!req.isUtility) {
        try {
          sanitizeCollidingOutputDimParams(modelBytes, req.label);
        } catch (sanitizeErr) {
          console.warn(`${req.label}: dim_param sanitizer skipped:`, sanitizeErr);
        }
      }
      const result = await withOrtLock(async () => {
        if (!req.skipCache) {
          const existingId = sessionIdByKey.get(req.key);
          const existing = existingId !== undefined ? sessionsById.get(existingId) : undefined;
          if (existing && existingId !== undefined) {
            const validProvider = req.forceWasm
              ? existing.provider === 'wasm'
              : existing.provider === 'webgpu';
            if (validProvider) {
              return {
                sessionId: existingId,
                provider: existing.provider,
                inputNames: [...existing.session.inputNames],
                outputNames: [...existing.session.outputNames],
                sawTransientGpuError: false,
                permanentlyFailedGpu: false,
              };
            }
            deleteSessionById(existingId);
            await releaseSessionSafe(existing);
          }
        }

        const hasWebGPU = await detectWebGPU();
        const candidates: WorkerProvider[] =
          hasWebGPU && !req.forceWasm && !req.skipGpu ? ['webgpu', 'wasm'] : ['wasm'];
        const optLevels: GraphOptLevel[] =
          req.optLevels && req.optLevels.length > 0 ? req.optLevels : ['all', 'basic', 'disabled'];
        let lastErr: unknown = null;
        let sawTransientGpuError = false;
        let permanentlyFailedGpu = false;

        for (const provider of candidates) {
          if (!req.isUtility) {
            await evictOldSrSessionsLocked(req.key, req.maxSrSessions);
          }

          let providerTransient = false;
          let reclaimedForRetry = false;

          for (let i = 0; i < optLevels.length; i++) {
            const graphOptimizationLevel = optLevels[i];
            const t0 = performance.now();
            try {
              post({
                id: req.id,
                type: 'progress',
                stage: `Initializing ${req.label} on ${provider.toUpperCase()}…`,
                ratio: 0.96,
              });
              const session = await createSessionForProviderLocked(
                modelBytes,
                provider,
                graphOptimizationLevel,
                req.useSimpleCache
              );
              console.info(
                `${req.label} initialized on ${provider.toUpperCase()} (opt=${graphOptimizationLevel}) in ${Math.round(performance.now() - t0)}ms`
              );

              const prevId = sessionIdByKey.get(req.key);
              if (prevId !== undefined) {
                const prev = deleteSessionById(prevId);
                if (prev && prev.session !== session) {
                  await releaseSessionSafe(prev);
                }
              }

              const sessionId = nextSessionId++;
              const entry: WorkerSessionEntry = {
                session,
                provider,
                key: req.key,
                isUtility: req.isUtility,
              };
              sessionsById.set(sessionId, entry);
              sessionIdByKey.set(req.key, sessionId);

              return {
                sessionId,
                provider,
                inputNames: [...session.inputNames],
                outputNames: [...session.outputNames],
                sawTransientGpuError,
                permanentlyFailedGpu,
              };
            } catch (err) {
              lastErr = err;
              if (provider === 'webgpu') {
                const transient = isTransientWebGPUError(err);
                if (transient) {
                  sawTransientGpuError = true;
                  providerTransient = true;
                }
                console.warn(
                  `${req.label} WebGPU init failed (opt=${graphOptimizationLevel}):`,
                  err
                );
                if (transient && !reclaimedForRetry) {
                  reclaimedForRetry = true;
                  await releaseAllWebGPUSessionsLocked(req.key);
                  if (isDeviceLostError(err)) {
                    try {
                      const dev = ort.env.webgpu.device as unknown as MinimalGPUDevice | undefined;
                      ort.env.webgpu.device = undefined;
                      dev?.destroy?.();
                    } catch {
                      // Ignore destroy errors.
                    }
                  }
                  i--;
                  continue;
                }
              }
            }
          }

          if (provider === 'webgpu' && !providerTransient && !req.optLevels) {
            permanentlyFailedGpu = true;
          }
        }

        throw new Error(
          `Could not initialize ${req.modelName} in browser: ${getErrorMessage(lastErr)}`
        );
      });

      post({ id: req.id, type: 'ok', result });
      return;
    }

    if (req.type === 'runSession') {
      const outputPayload = await withOrtLock(async () => {
        const entry = sessionsById.get(req.sessionId);
        if (!entry) {
          throw new Error('Neural session was released or WebGPU device was lost.');
        }

        const feeds: Record<string, ort.Tensor> = {};
        const inputTensors: ort.Tensor[] = [];
        for (const f of req.feeds) {
          const data = new Float32Array(f.buffer);
          const tensor = new ort.Tensor(f.type as 'float32', data, f.dims);
          feeds[f.name] = tensor;
          inputTensors.push(tensor);
        }

        let outputs: ort.InferenceSession.OnnxValueMapType | null = null;
        try {
          outputs = await entry.session.run(feeds);
          const serialized: Record<string, { type: string; dims: number[]; buffer: ArrayBuffer }> = {};
          const transfers: Transferable[] = [];
          for (const outName of Object.keys(outputs)) {
            const outTensor = outputs[outName];
            const extracted = extractTypedArrayBuffer(outTensor.data);
            serialized[outName] = {
              type: extracted.type,
              dims: outTensor.dims.map((d) => Number(d)),
              buffer: extracted.buffer,
            };
            if (extracted.transfer) {
              transfers.push(extracted.transfer);
            }
          }
          return { serialized, transfers };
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
          for (const t of inputTensors) {
            try {
              t.dispose();
            } catch {
              // Ignore dispose errors on lost devices.
            }
          }
        }
      });

      post({ id: req.id, type: 'ok', result: outputPayload.serialized }, outputPayload.transfers);
      return;
    }
  } catch (err) {
    post({
      id: req.id,
      type: 'error',
      message: getErrorMessage(err),
      isTransient: isTransientWebGPUError(err),
      isDeviceLost: isDeviceLostError(err),
    });
  }
};
