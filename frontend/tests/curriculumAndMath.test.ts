import { describe, expect, it } from 'vitest';
import katex from 'katex';
import { ALL_LESSONS, LESSON_MAP } from '../src/data/curriculumIndex';
import { GLOSSARY_ENTRIES } from '../src/data/glossaryData';

describe('Curriculum, Formula & LSTM Rules Integrity', () => {
  it('has all 47 lessons with unique IDs and valid nextLessonId links', () => {
    expect(ALL_LESSONS).toHaveLength(47);
    const ids = new Set(ALL_LESSONS.map((l) => l.id));
    expect(ids.size).toBe(47);

    for (const lesson of ALL_LESSONS) {
      if (lesson.nextLessonId) {
        expect(LESSON_MAP[lesson.nextLessonId]).toBeDefined();
      }
      expect(lesson.learningObjectives.length).toBeGreaterThan(0);
      expect(lesson.knowledgeChecks.length).toBeGreaterThan(0);
    }
  });

  it('has balanced $ delimiters and valid KaTeX syntax in every lesson and glossary entry', () => {
    const inlineRegex = /\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g;

    const verifyProse = (text: string, ctx: string) => {
      const stripped = text.replace(/\\\$/g, '');
      const dollarCount = (stripped.match(/\$/g) || []).length;
      expect(dollarCount % 2, `Odd $ count in ${ctx}: ${text}`).toBe(0);

      for (const m of text.matchAll(inlineRegex)) {
        const latex = (m[1] ?? m[2]).trim();
        expect(() => katex.renderToString(latex, { throwOnError: true, strict: false })).not.toThrow();
      }
    };

    for (const l of ALL_LESSONS) {
      verifyProse(l.conceptIntroduction, `${l.id}.intro`);
      verifyProse(l.beginnerExplanation, `${l.id}.beginner`);
      verifyProse(l.technicalExplanation, `${l.id}.technical`);
      verifyProse(l.mathematicalExplanation, `${l.id}.math`);
      verifyProse(l.summary, `${l.id}.summary`);
      if (l.mathFormulaLatex) {
        expect(() =>
          katex.renderToString(l.mathFormulaLatex!, { throwOnError: true, strict: false })
        ).not.toThrow();
      }
    }

    for (const g of GLOSSARY_ENTRIES) {
      expect(() =>
        katex.renderToString(g.formulaLatex, { throwOnError: true, strict: false })
      ).not.toThrow();
    }
  });
});
