import React, { useState } from 'react';

interface ParameterCardProps {
  title: string;
  subtitle?: string;
  helpText?: string;
  accent?: boolean;
  collapsible?: boolean;
  defaultOpen?: boolean;
  summary?: string;
  onShowHelp?: (title: string, text: string) => void;
  children: React.ReactNode;
}

export const ParameterCard: React.FC<ParameterCardProps> = ({
  title,
  subtitle,
  helpText,
  accent = false,
  collapsible = false,
  defaultOpen = true,
  summary,
  onShowHelp,
  children,
}) => {
  const [open, setOpen] = useState(defaultOpen);
  const isOpen = collapsible ? open : true;

  return (
    <section className={`m3-card${accent ? ' m3-card-accent' : ''}${collapsible && !isOpen ? ' m3-card-collapsed' : ''}`}>
      <div className="m3-card-header">
        {collapsible ? (
          <button
            type="button"
            className="m3-card-toggle"
            aria-expanded={isOpen}
            onClick={() => setOpen((prev) => !prev)}
          >
            <div className="m3-card-title-group">
              <h3 className="m3-card-title">{title}</h3>
              {subtitle && !(!isOpen && summary) && <span className="m3-card-subtitle">{subtitle}</span>}
              {!isOpen && summary && <span className="m3-card-summary">{summary}</span>}
            </div>
            <svg
              className={`m3-card-chevron${isOpen ? ' open' : ''}`}
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <polyline points="6 9 12 15 18 9" />
            </svg>
          </button>
        ) : (
          <div className="m3-card-title-group">
            <h3 className="m3-card-title">{title}</h3>
            {subtitle && <span className="m3-card-subtitle">{subtitle}</span>}
          </div>
        )}
        {helpText && onShowHelp && (
          <button
            type="button"
            className="m3-help-btn"
            aria-label={`About ${title}`}
            title={`About ${title}`}
            onClick={() => onShowHelp(title, helpText)}
          >
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <circle cx="12" cy="12" r="10" />
              <path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3" />
              <path d="M12 17h.01" />
            </svg>
          </button>
        )}
      </div>
      {isOpen && <div className="m3-card-body">{children}</div>}
    </section>
  );
};
