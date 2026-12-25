export interface SegmentedChoice<T extends string> {
  id: T;
  label: string;
  hint: string;
  disabled?: boolean;
  title?: string;
}

interface SegmentedOptionProps<T extends string> {
  label?: string;
  choices: SegmentedChoice<T>[];
  value: T;
  layout?: 'row' | 'grid';
  hasActiveSelection?: boolean;
  disabled?: boolean;
  helpText?: string;
  onShowHelp?: (title: string, text: string) => void;
  onChange: (id: T) => void;
}

export function SegmentedOption<T extends string>({
  label,
  choices,
  value,
  layout = 'row',
  hasActiveSelection = true,
  disabled = false,
  helpText,
  onShowHelp,
  onChange,
}: SegmentedOptionProps<T>) {
  const activeChoice = hasActiveSelection ? choices.find((c) => c.id === value) : undefined;

  return (
    <div className="m3-seg-field">
      {label && (
        <div className="m3-option-title-row">
          <div className="m3-option-title-wrap">
            <span className="m3-field-label">{label}</span>
            {helpText && onShowHelp && (
              <button
                type="button"
                className="m3-model-help-btn"
                aria-label={`Explain ${label}`}
                title={`Explain ${label}`}
                onClick={() => onShowHelp(label, helpText)}
              >
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                  <circle cx="12" cy="12" r="10" />
                  <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
                  <path d="M12 17h.01" />
                </svg>
              </button>
            )}
          </div>
        </div>
      )}
      <div className={layout === 'grid' ? 'm3-connected-grid' : 'm3-connected-group'}>
        {choices.map((c) => {
          const isActive = hasActiveSelection && value === c.id;
          return (
            <button
              key={c.id}
              type="button"
              disabled={disabled || c.disabled}
              title={c.title ?? c.hint}
              className={`m3-seg-btn${isActive ? ' active' : ''}`}
              onClick={() => onChange(c.id)}
            >
              {c.label}
            </button>
          );
        })}
      </div>
      {activeChoice?.hint && (
        <p className="m3-option-hint">
          <strong>{activeChoice.label}:</strong> {activeChoice.hint}
        </p>
      )}
    </div>
  );
}
