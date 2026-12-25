import React, { useEffect, useMemo, useRef, useState } from 'react';

interface PresetPickerProps {
  values: string[];
  value: string;
  descriptions?: Record<string, string>;
  disabled?: boolean;
  onChange: (label: string) => void;
  onOpenChange?: (open: boolean) => void;
}

export const PresetPicker: React.FC<PresetPickerProps> = ({
  values,
  value,
  descriptions,
  disabled = false,
  onChange,
  onOpenChange,
}) => {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState('');
  const [highlightIdx, setHighlightIdx] = useState(0);
  const containerRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return values;
    return values.filter((v) => v.toLowerCase().includes(q));
  }, [values, query]);

  useEffect(() => {
    onOpenChange?.(open);
    if (!open) return;
    setQuery('');
    const idx = values.indexOf(value);
    setHighlightIdx(idx >= 0 ? idx : 0);
    const timer = window.setTimeout(() => inputRef.current?.focus(), 0);
    return () => window.clearTimeout(timer);
  }, [open, values, value, onOpenChange]);

  useEffect(() => {
    if (!open) return;
    const handleOutside = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, [open]);

  const selectItem = (label: string) => {
    setOpen(false);
    onChange(label);
  };

  return (
    <div className="m3-picker" ref={containerRef}>
      <button
        type="button"
        className={`m3-picker-field${open ? ' open' : ''}`}
        aria-haspopup="listbox"
        aria-expanded={open}
        disabled={disabled}
        title={descriptions?.[value.toLowerCase()]}
        onClick={() => {
          if (!disabled) setOpen((prev) => !prev);
        }}
      >
        <span className="m3-picker-value">{value}</span>
        <svg
          className={`m3-picker-chevron${open ? ' open' : ''}`}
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
      {open && (
        <div className="m3-picker-popup">
          <input
            ref={inputRef}
            type="text"
            className="m3-picker-input"
            placeholder="Filter presets…"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setHighlightIdx(0);
            }}
            onKeyDown={(e) => {
              if (e.key === 'Escape') {
                e.preventDefault();
                setOpen(false);
              } else if (e.key === 'ArrowDown') {
                e.preventDefault();
                setHighlightIdx((i) => Math.min(filtered.length - 1, i + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setHighlightIdx((i) => Math.max(0, i - 1));
              } else if (e.key === 'Enter') {
                e.preventDefault();
                if (filtered[highlightIdx]) {
                  selectItem(filtered[highlightIdx]);
                }
              }
            }}
          />
          <div className="m3-picker-list" role="listbox">
            {filtered.length === 0 ? (
              <div className="m3-picker-empty">No presets match “{query.trim()}”</div>
            ) : (
              filtered.map((item, idx) => (
                <button
                  key={item}
                  type="button"
                  role="option"
                  aria-selected={idx === highlightIdx}
                  title={descriptions?.[item.toLowerCase()]}
                  className={`m3-picker-item${idx === highlightIdx ? ' selected' : ''}${item === value ? ' current' : ''}`}
                  onMouseEnter={() => setHighlightIdx(idx)}
                  onClick={() => selectItem(item)}
                >
                  <span>{item}</span>
                  {item === value && (
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                      <polyline points="20 6 9 17 4 12" />
                    </svg>
                  )}
                </button>
              ))
            )}
          </div>
        </div>
      )}
    </div>
  );
};
