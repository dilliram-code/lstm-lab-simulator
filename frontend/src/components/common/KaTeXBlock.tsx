import React, { useMemo } from 'react';
import katex from 'katex';

interface KaTeXBlockProps {
  latex: string;
  displayMode?: boolean;
  className?: string;
  ariaLabel?: string;
}

export const KaTeXBlock: React.FC<KaTeXBlockProps> = ({
  latex,
  displayMode = false,
  className = '',
  ariaLabel,
}) => {
  const html = useMemo(() => {
    try {
      return katex.renderToString(latex, {
        displayMode,
        throwOnError: false,
        strict: false,
      });
    } catch {
      return latex;
    }
  }, [latex, displayMode]);

  if (displayMode) {
    return (
      <div
        className={`katex-display overflow-x-auto py-1 ${className}`}
        aria-label={ariaLabel || latex}
        dangerouslySetInnerHTML={{ __html: html }}
      />
    );
  }

  return (
    <span
      className={className}
      aria-label={ariaLabel || latex}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
};
