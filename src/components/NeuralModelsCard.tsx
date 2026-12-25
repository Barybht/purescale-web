import React, { useCallback, useEffect, useRef, useState } from 'react';
import { detectWebGPU, invalidateNeuralSession } from '../neural/engine';
import {
  clearModelCache,
  downloadModel,
  formatBytes,
  listModelStatuses,
  MODEL_REGISTRY,
  ModelKey,
  ModelStatus,
  saveLocalModel,
} from '../neural/models';
import { ParameterCard } from './ParameterCard';

interface NeuralModelsCardProps {
  disabled?: boolean;
  refreshSignal?: number;
  defaultOpen?: boolean;
  onShowHelp: (title: string, text: string) => void;
  onStatus?: (text: string) => void;
  onCacheChange?: (statuses: Record<ModelKey, ModelStatus>) => void;
  onDownloadProgress?: (ratio: number | null) => void;
}

interface ModelCategory {
  id: string;
  label: string;
  keys: ModelKey[];
}

const MODEL_CATEGORIES: ModelCategory[] = [
  {
    id: 'photo4x',
    label: 'Photo 4×',
    keys: ['photo', 'span', 'nomos4x', 'ultrasharp', 'realplksr'],
  },
  {
    id: 'photo2x',
    label: 'Photo 2×',
    keys: ['span2x', 'nomos2x'],
  },
  {
    id: 'anime',
    label: 'Anime & Manga',
    keys: ['anime', 'animesharp2x', 'manga', 'manga4x'],
  },
  {
    id: 'utilities',
    label: 'Utilities',
    keys: ['zerodce', 'yunet'],
  },
];

const MODEL_ORDER: ModelKey[] = MODEL_CATEGORIES.flatMap((c) => c.keys);

const HELP_TEXT =
  'PureScale runs compact ONNX weights directly inside your browser via ONNX Runtime Web (WebGPU when available, WASM fallback otherwise).\n\n' +
  'Download or import a model here to unlock it for selection in Execution engine, Color (Zero-DCE), and Portrait (YuNet eye clarity).\n\n' +
  'Use the single Import .onnx button to load a local file for offline use — PureScale matches standard filenames automatically, or lets you pick which slot to assign it to.';

function formatModelHelp(key: ModelKey): string {
  const spec = MODEL_REGISTRY[key];
  const scaleLine = spec.nativeScale > 1 ? `Native scale: ${spec.nativeScale}×` : 'Native scale: 1× (in-place)';
  const tileLine = spec.fixedTileSize ? `\nTiling: Fixed ${spec.fixedTileSize}×${spec.fixedTileSize} reflect-padded tiles` : '';
  return (
    `${spec.description}\n\n` +
    `Best for: ${spec.bestFor}\n\n` +
    `Model: ${spec.modelName}\n` +
    `Task: ${spec.task}\n` +
    `${scaleLine}\n` +
    `Size: ~${formatBytes(spec.approxBytes)}\n` +
    `License: ${spec.license}${tileLine}`
  );
}

function normalizeToken(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function detectModelKeyFromFileName(fileName: string): ModelKey | null {
  const lower = fileName.toLowerCase();
  const base = lower.endsWith('.onnx') ? lower.slice(0, -5) : lower;
  const norm = normalizeToken(base);

  // Exact match on localFile or modelName first
  for (const key of MODEL_ORDER) {
    const spec = MODEL_REGISTRY[key];
    const localBase = spec.localFile.toLowerCase().replace(/\.onnx$/, '');
    if (lower === spec.localFile.toLowerCase() || base === localBase || base === spec.modelName.toLowerCase()) {
      return key;
    }
  }

  // Normalized substring match (prefer longest match to avoid 2x/4x or anime/animesharp collisions)
  let bestKey: ModelKey | null = null;
  let bestScore = 0;
  for (const key of MODEL_ORDER) {
    const spec = MODEL_REGISTRY[key];
    const candidates = [
      normalizeToken(spec.localFile.replace(/\.onnx$/i, '')),
      normalizeToken(spec.modelName),
    ];
    for (const cand of candidates) {
      if (cand.length >= 6 && (norm.includes(cand) || cand.includes(norm))) {
        if (cand.length > bestScore) {
          bestScore = cand.length;
          bestKey = key;
        }
      }
    }
  }
  return bestKey;
}

export const NeuralModelsCard: React.FC<NeuralModelsCardProps> = ({
  disabled = false,
  refreshSignal = 0,
  defaultOpen = false,
  onShowHelp,
  onStatus,
  onCacheChange,
  onDownloadProgress,
}) => {
  const [statuses, setStatuses] = useState<Record<ModelKey, ModelStatus> | null>(null);
  const [hasWebGPU, setHasWebGPU] = useState<boolean | null>(null);
  const [busyKey, setBusyKey] = useState<ModelKey | null>(null);
  const [dlPct, setDlPct] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [pendingTarget, setPendingTarget] = useState<ModelKey>('photo');
  const fileRef = useRef<HTMLInputElement>(null);
  const mountedRef = useRef(true);
  const downloadAbortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      downloadAbortRef.current?.abort();
      downloadAbortRef.current = null;
    };
  }, []);

  const refresh = useCallback(async () => {
    const [map, gpu] = await Promise.all([listModelStatuses(), detectWebGPU()]);
    if (!mountedRef.current) return;
    setStatuses(map);
    setHasWebGPU(gpu);
    onCacheChange?.(map);
  }, [onCacheChange]);

  useEffect(() => {
    void refresh();
  }, [refresh, refreshSignal]);

  const importFileForKey = async (key: ModelKey, file: File) => {
    setBusyKey(key);
    setErrorMsg(null);
    try {
      await saveLocalModel(key, file);
      invalidateNeuralSession(key);
      if (!mountedRef.current) return;
      await refresh();
      if (mountedRef.current) {
        onStatus?.(`Loaded local ${file.name} for ${MODEL_REGISTRY[key].label}.`);
      }
    } catch (err) {
      if (!mountedRef.current) return;
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(msg);
      onStatus?.(`Failed to import ONNX model: ${msg}`);
    } finally {
      if (mountedRef.current) setBusyKey(null);
    }
  };

  const handleDownload = async (key: ModelKey) => {
    if (disabled || busyKey) return;
    setBusyKey(key);
    setDlPct(0);
    setErrorMsg(null);
    const spec = MODEL_REGISTRY[key];
    onStatus?.(`Downloading ${spec.label} (${formatBytes(spec.approxBytes)})…`);
    onDownloadProgress?.(0.02);
    const ac = new AbortController();
    downloadAbortRef.current = ac;
    try {
      await downloadModel(
        key,
        (ratio) => {
          if (!mountedRef.current) return;
          setDlPct(Math.round(ratio * 100));
          onDownloadProgress?.(ratio);
        },
        ac.signal
      );
      invalidateNeuralSession(key);
      if (!mountedRef.current) return;
      await refresh();
      if (mountedRef.current) {
        onStatus?.(`Cached ${spec.label} (${spec.modelName}) in browser storage.`);
      }
    } catch (err) {
      if (!mountedRef.current || ac.signal.aborted) return;
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMsg(msg);
      onStatus?.(`Model download failed: ${msg}`);
    } finally {
      if (downloadAbortRef.current === ac) downloadAbortRef.current = null;
      if (mountedRef.current) {
        setBusyKey(null);
        setDlPct(0);
        onDownloadProgress?.(null);
      }
    }
  };

  const handleImportClick = () => {
    if (disabled || busyKey) return;
    setErrorMsg(null);
    fileRef.current?.click();
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const matched = detectModelKeyFromFileName(file.name);
    if (matched) {
      setPendingFile(null);
      await importFileForKey(matched, file);
    } else {
      setPendingTarget('photo');
      setPendingFile(file);
    }
  };

  const handleConfirmPendingImport = async () => {
    if (!pendingFile || disabled || busyKey) return;
    const file = pendingFile;
    const key = pendingTarget;
    setPendingFile(null);
    await importFileForKey(key, file);
  };

  const handleClearOne = async (key: ModelKey) => {
    if (disabled || busyKey) return;
    setErrorMsg(null);
    await clearModelCache(key);
    invalidateNeuralSession(key);
    if (!mountedRef.current) return;
    await refresh();
    if (mountedRef.current) {
      onStatus?.(`Removed cached weights for ${MODEL_REGISTRY[key].label}.`);
    }
  };

  const handleClearAll = async () => {
    if (disabled || busyKey) return;
    setErrorMsg(null);
    await clearModelCache();
    invalidateNeuralSession();
    if (!mountedRef.current) return;
    await refresh();
    if (mountedRef.current) {
      onStatus?.('Cleared cached ONNX models from browser storage.');
    }
  };

  const cachedCount = statuses ? MODEL_ORDER.filter((k) => statuses[k].cached).length : 0;
  const anyCached = cachedCount > 0;
  const runtimeLabel =
    hasWebGPU === null ? 'Checking runtime…' : hasWebGPU ? 'WebGPU ready' : 'WASM CPU';
  const summaryText = `${cachedCount}/${MODEL_ORDER.length} cached · ${runtimeLabel}`;

  return (
    <ParameterCard
      title="Neural models"
      subtitle="ONNX browser weights"
      summary={summaryText}
      helpText={HELP_TEXT}
      collapsible
      defaultOpen={defaultOpen}
      onShowHelp={onShowHelp}
    >
      <input
        ref={fileRef}
        type="file"
        accept=".onnx"
        className="m3-visually-hidden"
        onChange={handleFileChange}
      />

      <div className="m3-model-toolbar">
        <button
          type="button"
          className="m3-btn m3-btn-sm m3-btn-tonal m3-model-toolbar-btn"
          title="Import a local .onnx file (auto-matches standard filenames)"
          disabled={disabled || busyKey !== null}
          onClick={handleImportClick}
        >
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="17 8 12 3 7 8" />
            <line x1="12" y1="3" x2="12" y2="15" />
          </svg>
          Import .onnx
        </button>

        {anyCached && (
          <button
            type="button"
            className="m3-btn m3-btn-sm m3-btn-outlined m3-model-clear-btn"
            disabled={disabled || busyKey !== null}
            onClick={() => void handleClearAll()}
          >
            Clear cached
          </button>
        )}
      </div>

      {pendingFile && (
        <div className="m3-model-assign">
          <span className="m3-option-hint">
            Assign <strong>{pendingFile.name}</strong> to:
          </span>
          <select
            className="m3-model-select"
            value={pendingTarget}
            aria-label="Target model slot"
            onChange={(e) => setPendingTarget(e.target.value as ModelKey)}
          >
            {MODEL_CATEGORIES.map((cat) => (
              <optgroup key={cat.id} label={cat.label}>
                {cat.keys.map((key) => (
                  <option key={key} value={key}>
                    {MODEL_REGISTRY[key].label} ({MODEL_REGISTRY[key].modelName})
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
          <div className="m3-model-assign-actions">
            <button
              type="button"
              className="m3-btn m3-btn-sm m3-btn-filled m3-model-import-btn"
              onClick={() => void handleConfirmPendingImport()}
            >
              Save to slot
            </button>
            <button
              type="button"
              className="m3-btn m3-btn-sm m3-btn-tonal m3-model-import-btn"
              onClick={() => setPendingFile(null)}
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {errorMsg && <p className="m3-model-error">{errorMsg}</p>}

      <div className="m3-model-categories">
        {MODEL_CATEGORIES.map((cat) => {
          const catCached = statuses ? cat.keys.filter((k) => statuses[k].cached).length : 0;
          return (
            <section key={cat.id} className="m3-model-group" aria-label={cat.label}>
              <div className="m3-model-group-header">
                <span className="m3-model-group-title">{cat.label}</span>
                <span className="m3-model-group-count">
                  {catCached}/{cat.keys.length}
                </span>
              </div>
              <div className="m3-model-list">
                {cat.keys.map((key) => {
                  const spec = MODEL_REGISTRY[key];
                  const st = statuses?.[key];
                  const isBusy = busyKey === key;
                  const statusLabel = isBusy
                    ? dlPct > 0
                      ? `Downloading ${dlPct}%`
                      : 'Loading…'
                    : st?.cached
                      ? `${st.source === 'local' ? 'Local' : 'Cached'} · ${formatBytes(st.sizeBytes)}`
                      : `${formatBytes(spec.approxBytes)} · Not cached`;

                  return (
                    <div key={key} className="m3-model-row" title={spec.description}>
                      <div className="m3-model-info">
                        <div className="m3-model-name-row">
                          <span className="m3-model-name">{spec.label}</span>
                          <button
                            type="button"
                            className="m3-model-help-btn"
                            aria-label={`About ${spec.label}`}
                            title={`About ${spec.label}`}
                            onClick={() => onShowHelp(spec.label, formatModelHelp(key))}
                          >
                            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                              <circle cx="12" cy="12" r="10" />
                              <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
                              <path d="M12 17h.01" />
                            </svg>
                          </button>
                        </div>
                        <span className="m3-option-hint">{spec.task}</span>
                        <span
                          className="m3-model-meta"
                          style={{ color: st?.cached ? 'var(--md-ok)' : 'var(--md-on-surface-muted)' }}
                        >
                          {statusLabel}
                        </span>
                        {isBusy && (
                          <div className="m3-model-progress" aria-hidden="true">
                            <div
                              className="m3-model-progress-fill"
                              style={{ transform: `scaleX(${Math.max(0.06, dlPct / 100)})` }}
                            />
                          </div>
                        )}
                      </div>

                      <div className="m3-model-actions">
                        {!st?.cached ? (
                          <button
                            type="button"
                            className="m3-icon-btn m3-model-icon-btn"
                            title={`Download ${spec.label}`}
                            aria-label={`Download ${spec.label}`}
                            disabled={disabled || busyKey !== null}
                            onClick={() => void handleDownload(key)}
                          >
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                              <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                              <polyline points="7 10 12 15 17 10" />
                              <line x1="12" y1="15" x2="12" y2="3" />
                            </svg>
                          </button>
                        ) : (
                          <button
                            type="button"
                            className="m3-icon-btn m3-model-icon-btn m3-model-delete-btn"
                            title={`Remove cached ${spec.label}`}
                            aria-label={`Remove cached ${spec.label}`}
                            disabled={disabled || busyKey !== null}
                            onClick={() => void handleClearOne(key)}
                          >
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                              <polyline points="3 6 5 6 21 6" />
                              <path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6" />
                              <path d="M10 11v6" />
                              <path d="M14 11v6" />
                            </svg>
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>
          );
        })}
      </div>
    </ParameterCard>
  );
};
