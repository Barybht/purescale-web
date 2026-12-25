import React, { useRef, useState } from 'react';
import { formatBytes } from '../neural/models';
import {
  createDefaultConfig,
  MODE_ENUM_TO_LABEL,
  MODE_LABEL_TO_ENUM,
  OutputFormat,
  PipelineConfig,
  ProcessingMode,
} from '../types/purescale';
import { LabeledSlider } from './LabeledSlider';
import { ParameterCard } from './ParameterCard';
import { SegmentedOption } from './SegmentedOption';
import { SwitchToggle } from './SwitchToggle';

export type BatchItemStatus = 'queued' | 'processing' | 'done' | 'error' | 'cancelled';

type EngineModeLabel = 'PureDSP' | 'Neural AI' | 'Hybrid';

export interface BatchItem {
  id: string;
  file: File;
  baseName: string;
  thumbUrl: string;
  status: BatchItemStatus;
  progress: number;
  stage?: string;
  error?: string;
  origW?: number;
  origH?: number;
  outW?: number;
  outH?: number;
  outBlob?: Blob;
  outExt?: string;
  outFileName?: string;
  latencyMs?: number;
  styleTag?: string;
  backendName?: string;
}

interface BatchEnhanceCardProps {
  items: BatchItem[];
  config: PipelineConfig;
  presetLabel: string;
  autoTuneEach: boolean;
  anySrCached: boolean;
  isAnyProcessing: boolean;
  isZipping: boolean;
  onModeChange: (mode: ProcessingMode) => void;
  onAutoTuneEachChange: (next: boolean) => void;
  onScaleChange: (scale: number) => void;
  onToggleMemoryGuard: (enabled: boolean) => void;
  onMaxMegapixelsChange: (mp: number) => void;
  onFormatChange: (fmt: OutputFormat) => void;
  onAddFiles: (files: FileList | File[]) => void;
  onShowHelp: (title: string, text: string) => void;
}

const FORMAT_CHOICES: OutputFormat[] = ['PNG', 'JPEG', 'WebP'];
const DEFAULT_MEMORY_GUARD = createDefaultConfig().max_megapixels;

const HELP_TEXT =
  'Enhance multiple images locally in your browser without uploading anything.\n\n' +
  'Choose your Processing engine right here: PureDSP (fast math DSP, zero neural downloads), Neural AI (ONNX super-resolution), or Hybrid (ONNX super-resolution plus full PureDSP cleanup and grading).\n\n' +
  'Enable "Auto-tune each image" to run signal diagnostics and tailor parameters independently per photo (downloading any needed models once in Neural AI or Hybrid mode).\n\n' +
  'Manage queued images, preview split comparisons, or download results directly from the batch grid on the right.';

export const BatchEnhanceCard: React.FC<BatchEnhanceCardProps> = ({
  items,
  config,
  presetLabel,
  autoTuneEach,
  anySrCached,
  isAnyProcessing,
  isZipping,
  onModeChange,
  onAutoTuneEachChange,
  onScaleChange,
  onToggleMemoryGuard,
  onMaxMegapixelsChange,
  onFormatChange,
  onAddFiles,
  onShowHelp,
}) => {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const doneItems = items.filter((it) => it.status === 'done' && it.outBlob);
  const modeLabel = MODE_ENUM_TO_LABEL[config.mode] as EngineModeLabel;
  const effectiveEngineLabel = autoTuneEach
    ? `Auto-tune · ${modeLabel}`
    : `${modeLabel} · ${presetLabel}`;
  const profileLabel = effectiveEngineLabel;
  const totalOutBytes = doneItems.reduce((sum, it) => sum + (it.outBlob?.size ?? 0), 0);
  const controlsLocked = isAnyProcessing || isZipping;

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    if (controlsLocked) return;
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onAddFiles(e.dataTransfer.files);
    }
  };

  return (
    <ParameterCard
      title="Batch settings"
      subtitle={
        items.length === 0
          ? `${profileLabel} · local processing`
          : totalOutBytes > 0
            ? `${formatBytes(totalOutBytes)} · ${profileLabel}`
            : profileLabel
      }
      helpText={HELP_TEXT}
      onShowHelp={onShowHelp}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        multiple
        className="m3-visually-hidden"
        onChange={(e) => {
          if (e.target.files && e.target.files.length > 0) {
            onAddFiles(e.target.files);
          }
          e.target.value = '';
        }}
      />

      {/* Dropzone & file picker */}
      <div
        className={`m3-batch-drop${dragOver ? ' dragover' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!controlsLocked) setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
      >
        <p className="m3-batch-drop-text">
          Drop multiple images here or pick from your device.
        </p>
        <button
          type="button"
          className="m3-btn m3-btn-tonal m3-batch-add-btn"
          disabled={controlsLocked}
          onClick={() => inputRef.current?.click()}
        >
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <line x1="12" y1="5" x2="12" y2="19" />
            <line x1="5" y1="12" x2="19" y2="12" />
          </svg>
          Add images
        </button>
      </div>

      {/* Processing engine selector */}
      <SegmentedOption<EngineModeLabel>
        label="Processing engine"
        value={modeLabel}
        disabled={controlsLocked}
        onShowHelp={onShowHelp}
        helpText={
          'Choose how queued images are processed.\n\n' +
          'PureDSP: Deterministic mathematical signal processing — fastest speed with zero neural weight downloads.\n' +
          'Neural AI: Runs ONNX deep super-resolution for reconstructed detail, plus optional pyramid polish.\n' +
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
            hint: 'ONNX deep super-resolution with optional multiscale pyramid polish.',
          },
          {
            id: 'Hybrid',
            label: 'Hybrid',
            hint: 'ONNX super-resolution combined with full PureDSP color, tone, and denoise refinement.',
          },
        ]}
        onChange={(m) => onModeChange(MODE_LABEL_TO_ENUM[m])}
      />
      {!anySrCached && config.mode !== ProcessingMode.PURE_DSP && (
        <p className="m3-field-note">
          Missing neural upscaler weights will download automatically when the batch starts.
        </p>
      )}

      {/* Output scale slider */}
      <LabeledSlider
        label="Magnification scale"
        value={config.scale}
        defaultValue={2.0}
        min={1.0}
        max={4.0}
        step={0.5}
        isFloat
        unit="×"
        hint="Resizes every batch output from 1.0× (in-place) up to 4.0×."
        helpText={
          'Controls the final output resolution multiplier for every image in the queue.\n\n' +
          '1.0× keeps original dimensions for pure cleanup and grading.\n' +
          '2.0× doubles width and height — balanced speed and detail.\n' +
          '3.0×–4.0× maximizes enlargement (watch device memory on large batches).'
        }
        onShowHelp={onShowHelp}
        disabled={controlsLocked}
        onChange={onScaleChange}
      />

      {/* Batch memory guard toggle & limit */}
      <SwitchToggle
        label="Memory guard"
        checked={config.enable_memory_guard}
        disabled={controlsLocked}
        onChange={onToggleMemoryGuard}
        onShowHelp={onShowHelp}
        helpText={
          'Optional safety cap on input and scaled output megapixels per image.\n\n' +
          'Off by default so full-resolution batch runs are never blocked; turn on to prevent memory exhaustion on large batches.'
        }
      />

      {config.enable_memory_guard && (
        <LabeledSlider
          label="Memory guard limit"
          value={config.max_megapixels}
          defaultValue={DEFAULT_MEMORY_GUARD}
          min={10}
          max={160}
          step={10}
          unit=" MP"
          hint="Caps maximum output pixel count per image to prevent tab crashes."
          helpText={
            'Safety limit on input and scaled output megapixels (width × height) for each queued image.\n\n' +
            'Raise above 60 MP if batching large high-resolution photos at 2×–4× on a device with plenty of RAM, or lower it to guard memory on phones.'
          }
          onShowHelp={onShowHelp}
          disabled={controlsLocked}
          onChange={onMaxMegapixelsChange}
        />
      )}

      {/* Output format selector */}
      <div className="m3-batch-control">
        <div className="m3-batch-control-head">
          <span className="m3-field-label">Output format</span>
        </div>
        <div className="m3-connected-group m3-batch-format-group" role="group" aria-label="Batch output format">
          {FORMAT_CHOICES.map((fmt) => {
            const active = config.output_format === fmt;
            return (
              <button
                key={fmt}
                type="button"
                disabled={controlsLocked}
                aria-pressed={active}
                className={`m3-seg-btn${active ? ' active' : ''}`}
                onClick={() => onFormatChange(fmt)}
              >
                {fmt}
              </button>
            );
          })}
        </div>
      </div>

      {/* Batch options */}
      <SwitchToggle
        label="Auto-tune each image"
        checked={autoTuneEach}
        disabled={controlsLocked}
        onChange={onAutoTuneEachChange}
        onShowHelp={onShowHelp}
        helpText={
          'When enabled, PureScale runs signal diagnostics and tailors denoise, deblur, pyramid, exposure, dehaze, white balance, and style profile per photo.\n\n' +
          'In PureDSP mode it stays 100% deterministic with zero neural downloads; in Neural AI or Hybrid mode it also picks and caches matching ONNX upscalers automatically.\n\n' +
          'When disabled, every image uses your exact current preset and manual slider settings.'
        }
      />

      {items.length === 0 && (
        <p className="m3-field-note">
          Images are decoded and released one at a time so large batches stay memory-safe on phones and laptops.
        </p>
      )}
    </ParameterCard>
  );
};
