import React from 'react';
import { AUTO_STYLE_CONFIDENCE, DiagnosticsResult } from '../types/purescale';
import { ParameterCard } from './ParameterCard';

interface DiagnosticsHUDCardProps {
  diagnostics: DiagnosticsResult | null;
  disabled?: boolean;
  onApplyAutoTune?: () => void;
  onShowHelp: (title: string, text: string) => void;
}

const HELP_TEXT =
  'Physical signal measurements of the loaded image.\n\n' +
  'Noise Floor: luma and chroma sensor noise estimates from Haar wavelets.\n' +
  'Optical Blur: noise-compensated defocus score from Laplacian variance.\n' +
  'Exposure & Clipping: mean luminance plus shadow/highlight clipping share.\n' +
  'Dynamic Entropy: histogram spread and active tonal levels.\n' +
  'JPEG Blocking: 2D 8×8 compression grid boundary ratio.\n' +
  'White Balance: midtone-weighted Shades-of-Gray temperature and tint shift.\n' +
  'Lighting Geometry: backlight ratio detection.\n' +
  'Atmospheric Haze: fog index from the dark channel.\n' +
  'PIQE Quality: block-level no-reference distortion score (lower is better).\n' +
  'FISH Sharpness: 3-level Haar wavelet edge energy index (higher is sharper).\n' +
  'Content Style: photo, anime, or manga classification.\n' +
  'Scene Semantics: detected sky, foliage, skin, and shadow share.\n\n' +
  'Auto-tune plan explains each recommended setting. Tap Apply auto-tune to download any missing recommended utilities/models and load those settings without enhancing yet, or use Auto to download, tune, and enhance in one step.';

export const DiagnosticsHUDCard: React.FC<DiagnosticsHUDCardProps> = ({
  diagnostics,
  disabled = false,
  onApplyAutoTune,
  onShowHelp,
}) => {
  const row = (label: string, text: string, color: string, tip: string) => (
    <div className="m3-diag-row" title={tip}>
      <span className="m3-diag-lbl">{label}</span>
      <span className="m3-diag-val" style={{ color }}>
        {text}
      </span>
    </div>
  );

  if (!diagnostics) {
    return (
      <ParameterCard
        title="Signal diagnostics"
        subtitle="Load an image to analyze"
        helpText={HELP_TEXT}
        collapsible
        defaultOpen={false}
        summary="Waiting for image"
        onShowHelp={onShowHelp}
      >
        <div className="m3-diag-empty">
          Open or drop an image to inspect noise floor, blur, exposure, JPEG blocking, PIQE quality, FISH sharpness, white balance, and scene semantics.
        </div>
      </ParameterCard>
    );
  }

  const noiseColor =
    diagnostics.noise_sigma < 3.0
      ? 'var(--md-ok)'
      : diagnostics.noise_sigma < 8.0
        ? 'var(--md-warn)'
        : 'var(--md-error)';
  const noiseCat =
    diagnostics.noise_category.charAt(0).toUpperCase() + diagnostics.noise_category.slice(1).toLowerCase();
  const noiseCompact =
    diagnostics.chroma_noise_sigma >= 2.0
      ? `${diagnostics.noise_sigma.toFixed(1)}/${diagnostics.chroma_noise_sigma.toFixed(1)}`
      : diagnostics.noise_sigma.toFixed(1);

  const piqeVal = diagnostics.piqe_score ?? 0;
  const piqeColor = piqeVal < 25 ? 'var(--md-ok)' : piqeVal < 48 ? 'var(--md-warn)' : 'var(--md-error)';
  const piqeCat = diagnostics.piqe_category || 'Good';

  const fishVal = diagnostics.fish_sharpness ?? 0;
  const fishColor = fishVal >= 6.0 ? 'var(--md-ok)' : fishVal >= 3.5 ? 'var(--md-warn)' : 'var(--md-error)';
  const fishCat = diagnostics.fish_category || 'Balanced';

  const blurColor =
    diagnostics.blur_score < 0.3
      ? 'var(--md-ok)'
      : diagnostics.blur_score < 0.6
        ? 'var(--md-warn)'
        : 'var(--md-error)';
  const blurCat =
    diagnostics.blur_category.charAt(0).toUpperCase() + diagnostics.blur_category.slice(1).toLowerCase();
  const blurText = `${diagnostics.blur_score.toFixed(2)} · ${blurCat}`;

  const lum = Math.round(diagnostics.mean_luminance);
  const clipWarn = diagnostics.shadow_clipping > 5 || diagnostics.highlight_clipping > 3;
  const exposureColor = clipWarn ? 'var(--md-warn)' : 'var(--md-on-surface)';
  const exposureText = `${lum} · S ${diagnostics.shadow_clipping.toFixed(1)}% / H ${diagnostics.highlight_clipping.toFixed(1)}%`;

  const entropyText = `${diagnostics.entropy.toFixed(1)} bits · ${diagnostics.dynamic_range} lvls`;

  const blockColor = diagnostics.jpeg_blocking_detected ? 'var(--md-warn)' : 'var(--md-ok)';
  const blockText = `${diagnostics.jpeg_blocking_score.toFixed(2)} · ${diagnostics.jpeg_blocking_detected ? 'Blocked' : 'Clean'}`;

  const tintVal = diagnostics.color_tint_offset || 0;
  const castColor =
    diagnostics.color_cast_kelvin === 0 && tintVal === 0 ? 'var(--md-ok)' : 'var(--md-primary)';
  const fmtSigned = (n: number) => (n >= 0 ? `+${n}` : `${n}`);
  const castName =
    diagnostics.color_cast_name.charAt(0).toUpperCase() + diagnostics.color_cast_name.slice(1).toLowerCase();
  const castText = `${fmtSigned(diagnostics.color_cast_kelvin)}K / ${fmtSigned(tintVal)}T · ${castName}`;

  const lightColor = diagnostics.backlight_detected ? 'var(--md-warn)' : 'var(--md-ok)';
  const lightText = `${diagnostics.backlight_detected ? 'Backlit' : 'Balanced'} · ${diagnostics.backlight_ratio.toFixed(1)}×`;

  const hazeColor = diagnostics.haze_detected ? 'var(--md-error)' : 'var(--md-ok)';
  const hazeText = `${diagnostics.haze_index.toFixed(2)} · ${diagnostics.haze_detected ? 'Haze' : 'Clear'}`;

  const styleColor =
    diagnostics.style_confidence >= AUTO_STYLE_CONFIDENCE ? 'var(--md-primary)' : 'var(--md-warn)';
  const styleTitle =
    diagnostics.suggested_style.charAt(0).toUpperCase() + diagnostics.suggested_style.slice(1);
  const styleText = `${styleTitle} · ${Math.round(diagnostics.style_confidence * 100)}%`;

  const semEntries = Object.entries(diagnostics.semantic_breakdown || {})
    .filter(([, v]) => (v ?? 0) > 0.05)
    .sort((a, b) => (b[1] ?? 0) - (a[1] ?? 0))
    .slice(0, 4)
    .map(([k, v]) => ({
      name: k.charAt(0).toUpperCase() + k.slice(1),
      pct: `${Math.round((v ?? 0) * 100)}%`,
    }));

  const explanations = diagnostics.explanations ?? [];
  const summary = `σ ${diagnostics.noise_sigma.toFixed(1)} · PIQE ${piqeVal.toFixed(0)} · FISH ${fishVal.toFixed(1)}`;

  return (
    <ParameterCard
      title="Signal diagnostics"
      subtitle={`${styleTitle} · ${noiseCat} noise`}
      summary={summary}
      helpText={HELP_TEXT}
      collapsible
      defaultOpen={false}
      onShowHelp={onShowHelp}
    >
      <div className="m3-diag-kpis">
        <div
          className="m3-diag-kpi"
          title="Estimated luma/chroma sensor noise sigma from Haar wavelet detail bands (lower is cleaner)"
        >
          <span className="m3-diag-kpi-lbl">Noise σ</span>
          <span className="m3-diag-kpi-val" style={{ color: noiseColor }}>{noiseCompact}</span>
          <span className="m3-diag-kpi-sub">{noiseCat}</span>
        </div>
        <div
          className="m3-diag-kpi"
          title="Perception-based Image Quality Evaluator — no-reference block distortion score (lower is better)"
        >
          <span className="m3-diag-kpi-lbl">PIQE</span>
          <span className="m3-diag-kpi-val" style={{ color: piqeColor }}>{piqeVal.toFixed(1)}</span>
          <span className="m3-diag-kpi-sub">{piqeCat}</span>
        </div>
        <div
          className="m3-diag-kpi"
          title="Fast Image Sharpness — 3-level Haar wavelet edge energy score (higher is sharper)"
        >
          <span className="m3-diag-kpi-lbl">FISH</span>
          <span className="m3-diag-kpi-val" style={{ color: fishColor }}>{fishVal.toFixed(1)}</span>
          <span className="m3-diag-kpi-sub">{fishCat}</span>
        </div>
      </div>

      <div className="m3-diag-grid">
        {row('Optical blur', blurText, blurColor, 'Noise-compensated defocus estimate from Laplacian variance (lower is sharper)')}
        {row('Exposure', exposureText, exposureColor, 'Mean luminance (0–255) and clipped shadow/highlight percentages')}
        {row('Dynamic range', entropyText, 'var(--md-on-surface)', 'Histogram Shannon entropy in bits and active tonal span')}
        {row('JPEG blocking', blockText, blockColor, '2D 8×8 compression grid boundary ratio across horizontal and vertical edges')}
        {row('White balance', castText, castColor, 'Estimated midtone color temperature and green/magenta tint offset')}
        {row('Lighting', lightText, lightColor, 'Foreground-to-background luminance ratio indicating backlighting')}
        {row('Haze index', hazeText, hazeColor, 'Atmospheric veil density estimated from the dark channel')}
        {row('Content style', styleText, styleColor, 'Detected visual domain (Photo, Anime, or Manga) and confidence')}
        <div className="m3-diag-sem-row" title="Detected scene regions used to steer local sharpening and denoising">
          <span className="m3-diag-lbl">Semantics</span>
          <div className="m3-diag-sem-items">
            {semEntries.length > 0 ? (
              semEntries.map((item) => (
                <span key={item.name} className="m3-diag-sem-item">
                  {item.name} <strong>{item.pct}</strong>
                </span>
              ))
            ) : (
              <span className="m3-diag-sem-item">General</span>
            )}
          </div>
        </div>
      </div>

      {explanations.length > 0 && (
        <div className="m3-diag-plan">
          <span className="m3-diag-lbl">Auto-tune plan</span>
          <ul className="m3-diag-plan-list">
            {explanations.map((line, i) => (
              <li key={i}>{line}</li>
            ))}
          </ul>
        </div>
      )}

      {onApplyAutoTune && (
        <button
          type="button"
          className="m3-btn m3-btn-sm m3-btn-tonal m3-diag-apply-btn"
          disabled={disabled}
          onClick={onApplyAutoTune}
        >
          Apply auto-tune
        </button>
      )}
    </ParameterCard>
  );
};
