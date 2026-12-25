import React from 'react';

interface SwitchToggleProps {
  label: string;
  checked: boolean;
  disabled?: boolean;
  hint?: string;
  helpText?: string;
  onShowHelp?: (title: string, text: string) => void;
  onChange: (checked: boolean) => void;
}

export const SwitchToggle: React.FC<SwitchToggleProps> = ({
  label,
  checked,
  disabled = false,
  hint,
  helpText,
  onShowHelp,
  onChange,
}) => {
  return (
    <div
      role="switch"
      aria-checked={checked}
      aria-disabled={disabled}
      tabIndex={disabled ? -1 : 0}
      title={hint}
      className={`m3-switch-row${disabled ? ' disabled' : ''}`}
      onClick={() => {
        if (!disabled) onChange(!checked);
      }}
      onKeyDown={(e) => {
        if (!disabled && (e.key === ' ' || e.key === 'Enter')) {
          e.preventDefault();
          onChange(!checked);
        }
      }}
    >
      <div className="m3-switch-text">
        <div className="m3-option-title-wrap">
          <span className="m3-switch-label">{label}</span>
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
              onKeyDown={(e) => e.stopPropagation()}
            >
              <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <circle cx="12" cy="12" r="10" />
                <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
                <path d="M12 17h.01" />
              </svg>
            </button>
          )}
        </div>
        {hint && <span className="m3-option-hint">{hint}</span>}
      </div>
      <div className={`m3-switch-track${checked ? ' on' : ''}`}>
        <div className="m3-switch-thumb">
          {checked && (
            <svg className="m3-switch-check" width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <polyline points="20 6 9 17 4 12" />
            </svg>
          )}
        </div>
      </div>
    </div>
  );
};
