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

interface RichMathTextProps {
  text: string;
  className?: string;
}

/**
 * Renders prose containing inline `$...$` and display `$$...$$` LaTeX segments
 * cleanly using KaTeX while preserving plain text outside delimiters.
 */
export const RichMathText: React.FC<RichMathTextProps> = ({ text, className = '' }) => {
  const parts = useMemo(() => {
    if (!text.includes('$')) {
      return [{ type: 'text' as const, content: text }];
    }
    const tokens: Array<{ type: 'text' | 'inline' | 'display'; content: string }> = [];
    const regex = /\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g;
    let lastIdx = 0;
    let match: RegExpExecArray | null;

    while ((match = regex.exec(text)) !== null) {
      if (match.index > lastIdx) {
        tokens.push({ type: 'text', content: text.slice(lastIdx, match.index) });
      }
      if (match[1] !== undefined) {
        tokens.push({ type: 'display', content: match[1].trim() });
      } else if (match[2] !== undefined) {
        tokens.push({ type: 'inline', content: match[2].trim() });
      }
      lastIdx = regex.lastIndex;
    }

    if (lastIdx < text.length) {
      tokens.push({ type: 'text', content: text.slice(lastIdx) });
    }
    return tokens;
  }, [text]);

  return (
    <span className={className}>
      {parts.map((part, idx) => {
        if (part.type === 'text') {
          return <React.Fragment key={idx}>{part.content}</React.Fragment>;
        }
        if (part.type === 'display') {
          return <KaTeXBlock key={idx} latex={part.content} displayMode />;
        }
        return <KaTeXBlock key={idx} latex={part.content} className="mx-0.5 align-baseline" />;
      })}
    </span>
  );
};
