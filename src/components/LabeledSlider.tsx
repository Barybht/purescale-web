import React from 'react';

interface LabeledSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  defaultValue?: number;
  isFloat?: boolean;
  disabled?: boolean;
  unit?: string;
  hint?: string;
  helpText?: string;
  onShowHelp?: (title: string, text: string) => void;
  onChange: (value: number) => void;
}

function formatValue(val: number, step: number, isFloat: boolean): string {
  if (!isFloat) return String(Math.round(val));
  const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
  return val.toFixed(decimals);
}

export const LabeledSlider: React.FC<LabeledSliderProps> = ({
  label,
  value,
  min,
  max,
  step,
  defaultValue,
  isFloat = false,
  disabled = false,
  unit,
  hint,
  helpText,
  onShowHelp,
  onChange,
}) => {
  const span = Math.max(1e-9, max - min);
  const pct = Math.min(100, Math.max(0, ((value - min) / span) * 100));
  const formatted = formatValue(value, step, isFloat);
  const isModified = defaultValue !== undefined && Math.abs(value - defaultValue) > step * 0.25;

  const handleReset = () => {
    if (!disabled && defaultValue !== undefined && isModified) {
      onChange(defaultValue);
    }
  };

  return (
    <div className={`m3-slider-wrap${disabled ? ' disabled' : ''}`}>
      <div
        className="m3-slider-top"
        onDoubleClick={handleReset}
        title={isModified ? 'Double-click to reset to default' : hint}
      >
        <div className="m3-option-title-wrap">
          <span className="m3-slider-label">{label}</span>
          {helpText && onShowHelp && (
            <button
              type="button"
              className="m3-model-help-btn"
              aria-label={`Explain ${label}`}
              title={`Explain ${label}`}
              onClick={(e) => {
                e.stopPropagation();
                onShowHelp(label, helpText);
              }}
              onDoubleClick={(e) => e.stopPropagation()}
            >
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <circle cx="12" cy="12" r="10" />
                <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
                <path d="M12 17h.01" />
              </svg>
            </button>
          )}
        </div>
        <span className={`m3-slider-val${isModified ? ' modified' : ''}`}>
          {formatted}
          {unit ? unit : ''}
        </span>
      </div>
      {hint && <p className="m3-option-hint">{hint}</p>}
      <div className={`m3-slider-track-shell${disabled ? ' disabled' : ''}`}>
        <div className="m3-slider-bg">
          <div className="m3-slider-fill" style={{ width: `${pct}%` }} />
        </div>
        <div className="m3-slider-handle" style={{ left: `${pct}%` }} />
        <input
          type="range"
          className="m3-slider-input"
          aria-label={label}
          min={min}
          max={max}
          step={step}
          value={value}
          disabled={disabled}
          onDoubleClick={handleReset}
          onChange={(e) => {
            const raw = parseFloat(e.target.value);
            const parsed = isFloat ? raw : Math.round(raw);
            onChange(parsed);
          }}
        />
      </div>
    </div>
  );
};
