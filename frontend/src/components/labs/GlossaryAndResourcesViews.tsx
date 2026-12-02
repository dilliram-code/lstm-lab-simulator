import React, { useMemo, useState } from 'react';
import { Bookmark, Download, Plus, Search, Trash2 } from 'lucide-react';
import { useLab } from '../../context/LabContext';
import { GLOSSARY_ENTRIES } from '../../data/glossaryData';
import { KaTeXBlock } from '../common/KaTeXBlock';

// ============================================================================
// PART 17: SEARCHABLE KNOWLEDGE BASE & GLOSSARY
// ============================================================================
export const GlossaryView: React.FC = () => {
  const { navigateTo, saveEquation } = useLab();
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState<string>('All');

  const categories = ['All', 'Core Architecture', 'Gates & States', 'Mathematics', 'Training & Optimization', 'Sequence Models'];

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return GLOSSARY_ENTRIES.filter((entry) => {
      const catMatch = category === 'All' || entry.category === category;
      const textMatch =
        !q ||
        entry.term.toLowerCase().includes(q) ||
        entry.definition.toLowerCase().includes(q) ||
        entry.relatedConcepts.some((c) => c.toLowerCase().includes(q));
      return catMatch && textMatch;
    });
  }, [query, category]);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Technical Knowledge Base & Glossary ({GLOSSARY_ENTRIES.length} Terms)</h1>
        <p className="text-sm text-[var(--text-secondary)]">
          Search every term across LSTM architecture, mathematics, training, and modern sequence models.
        </p>
      </div>

      <div className="lab-card p-4 flex flex-col sm:flex-row gap-3">
        <div className="relative flex-1">
          <Search className="w-4 h-4 absolute left-3 top-2.5 text-[var(--text-muted)]" />
          <input
            aria-label="Filter glossary terms"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by term, formula, or concept..."
            className="w-full pl-9 pr-3 py-2 text-xs rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
          />
        </div>
        <div className="flex flex-wrap gap-1.5 text-xs">
          {categories.map((c) => (
            <button
              key={c}
              type="button"
              onClick={() => setCategory(c)}
              className={`px-2.5 py-1.5 rounded-lg font-medium ${
                category === c
                  ? 'bg-[var(--accent-blue)] text-white'
                  : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
              }`}
            >
              {c}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {filtered.map((g) => (
          <article key={g.id} className="lab-card p-5 space-y-3 text-xs">
            <div className="flex items-start justify-between gap-2">
              <div>
                <span className="text-[10px] uppercase font-bold text-[var(--accent-cyan)]">{g.category}</span>
                <h2 className="text-base font-bold mt-0.5">{g.term}</h2>
              </div>
              <button
                type="button"
                onClick={() => saveEquation(g.term, g.formulaLatex, g.definition)}
                className="px-2 py-1 rounded bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[11px] hover:border-[var(--accent-cyan)]"
              >
                Save Formula
              </button>
            </div>

            <p className="text-sm text-[var(--text-primary)] m-0">{g.definition}</p>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <div className="lab-elevated p-2.5">
                <strong className="text-emerald-400">Beginner:</strong> {g.beginnerExplanation}
              </div>
              <div className="lab-elevated p-2.5">
                <strong className="text-blue-400">Technical:</strong> {g.technicalExplanation}
              </div>
            </div>

            <div className="p-2.5 rounded-lg bg-[var(--bg-canvas)] border border-[var(--border-subtle)]">
              <KaTeXBlock latex={g.formulaLatex} displayMode />
            </div>

            <div className="text-[var(--text-secondary)]">
              <strong>Example:</strong> {g.example}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border-subtle)]/50">
              <div className="flex flex-wrap gap-1">
                {g.relatedConcepts.map((rc) => (
                  <span key={rc} className="px-2 py-0.5 rounded-full bg-[var(--bg-elevated)] text-[10px]">
                    {rc}
                  </span>
                ))}
              </div>
              {g.relevantLessons.map((rl) => (
                <button
                  key={rl.id}
                  type="button"
                  onClick={() => navigateTo(rl.section, rl.id)}
                  className="text-[11px] text-[var(--accent-cyan)] hover:underline font-semibold"
                >
                  Open {rl.title} →
                </button>
              ))}
            </div>
          </article>
        ))}
      </div>
    </div>
  );
};

// ============================================================================
// PART 18: NOTES, BOOKMARKS, FORMULA SHEETS & DOWNLOADABLE RESOURCES
// ============================================================================
export const ResourcesView: React.FC = () => {
  const { state, addNote, deleteNote, navigateTo } = useLab();
  const [noteTitle, setNoteTitle] = useState('');
  const [noteContent, setNoteContent] = useState('');

  const downloadMarkdown = (filename: string, content: string) => {
    const blob = new Blob([content], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const formulaSheetMd = `# LSTM Virtual Lab — Official Formula Reference Sheet
z_t = [h_(t-1); x_t]
f_t = sigmoid(W_f * z_t + b_f)
i_t = sigmoid(W_i * z_t + b_i)
C_tilde = tanh(W_C * z_t + b_C)
C_t = f_t (*) C_(t-1) + i_t (*) C_tilde
o_t = sigmoid(W_o * z_t + b_o)
h_t = o_t (*) tanh(C_t)

Parameters = 4 * H * (H + D + 1)
`;

  const exportNotesMd = `# Personal Study Notes (${state.userName})

${state.notes.map((n) => `## ${n.title} (${n.section})\n${n.content}\n`).join('\n')}
`;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Notes, Bookmarks & Downloadable Study Resources</h1>
          <p className="text-sm text-[var(--text-secondary)]">
            Manage personal lab notes, saved equations, bookmarks, lesson history, and exportable revision sheets.
          </p>
        </div>
        <div className="flex flex-wrap gap-2 text-xs">
          <button
            type="button"
            onClick={() => downloadMarkdown('lstm-formula-sheet.md', formulaSheetMd)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[var(--accent-blue)] text-white font-semibold"
          >
            <Download className="w-3.5 h-3.5" /> Formula Sheet (.md)
          </button>
          <button
            type="button"
            onClick={() => downloadMarkdown('my-lstm-study-notes.md', exportNotesMd)}
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] font-semibold"
          >
            <Download className="w-3.5 h-3.5" /> Export Study Notes
          </button>
        </div>
      </div>

      {/* Personal Notes */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
        <section className="lg:col-span-6 lab-card p-5 space-y-3 text-xs">
          <h2 className="text-base font-bold">Personal Lab Notes</h2>
          <div className="space-y-2">
            <input
              aria-label="Note title"
              value={noteTitle}
              onChange={(e) => setNoteTitle(e.target.value)}
              placeholder="Note title..."
              className="w-full px-3 py-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
            />
            <textarea
              aria-label="Note content"
              rows={3}
              value={noteContent}
              onChange={(e) => setNoteContent(e.target.value)}
              placeholder="Write observations, equation insights, or experiment takeaways..."
              className="w-full px-3 py-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
            />
            <button
              type="button"
              onClick={() => {
                if (!noteContent.trim()) return;
                addNote(noteTitle, 'resources', noteContent);
                setNoteTitle('');
                setNoteContent('');
              }}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[var(--accent-cyan)] text-slate-950 font-semibold"
            >
              <Plus className="w-3.5 h-3.5" /> Save Note
            </button>
          </div>

          <div className="space-y-2 pt-2">
            {state.notes.map((n) => (
              <div key={n.id} className="lab-elevated p-3 space-y-1">
                <div className="flex justify-between items-center">
                  <strong>{n.title}</strong>
                  <button
                    type="button"
                    onClick={() => deleteNote(n.id)}
                    aria-label={`Delete note ${n.title}`}
                    className="text-rose-400 p-1"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
                <p className="m-0 text-[var(--text-secondary)]">{n.content}</p>
              </div>
            ))}
          </div>
        </section>

        {/* Bookmarks + Saved Equations */}
        <section className="lg:col-span-6 space-y-5 text-xs">
          <div className="lab-card p-5 space-y-3">
            <h2 className="text-base font-bold flex items-center gap-1.5">
              <Bookmark className="w-4 h-4 text-amber-400" /> Bookmarks ({state.bookmarks.length})
            </h2>
            {state.bookmarks.map((bm) => (
              <div key={bm.id} className="lab-elevated p-2.5 flex justify-between items-center">
                <span>{bm.label}</span>
                <button
                  type="button"
                  onClick={() => navigateTo(bm.section, bm.lessonId)}
                  className="text-[var(--accent-cyan)] font-semibold hover:underline"
                >
                  Open →
                </button>
              </div>
            ))}
          </div>

          <div className="lab-card p-5 space-y-3">
            <h2 className="text-base font-bold">Saved Equations & Formula Reference</h2>
            {state.savedEquations.map((eq) => (
              <div key={eq.id} className="lab-elevated p-3 space-y-1">
                <div className="font-bold">{eq.title}</div>
                <KaTeXBlock latex={eq.latex} displayMode />
                <div className="text-[var(--text-secondary)]">{eq.note}</div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Practice Worksheets, Revision Summary & Lesson History */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5 text-xs">
        <section className="lab-card p-5 space-y-2">
          <h2 className="text-base font-bold">Practice Worksheets & Revision Summary</h2>
          <p className="text-[var(--text-secondary)]">
            Downloadable practice sheets covering hand calculations of all 6 LSTM equations, tensor shape matching, and BPTT gradient derivations.
          </p>
          <button
            type="button"
            onClick={() =>
              downloadMarkdown(
                'lstm-practice-worksheet.md',
                `# LSTM Practice Worksheet\n\n1. Given x_t=[0.5], h_(t-1)=[0.2], C_(t-1)=[0.9], W_f=[[0.4, 0.6]], b_f=[0.1], compute f_t and f_t * C_(t-1).\n2. Compute parameter count of LSTM(input=5, hidden=12).\n3. Explain why C_t preserves gradients better than simple RNN h_t.\n`
              )
            }
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] font-semibold"
          >
            <Download className="w-3.5 h-3.5" /> Download Practice Worksheet (.md)
          </button>
        </section>

        <section className="lab-card p-5 space-y-2">
          <h2 className="text-base font-bold">Recent Lesson History</h2>
          {state.lessonHistory.length === 0 ? (
            <p className="text-[var(--text-muted)]">Visit lessons in Modules 1–4 to populate your study timeline.</p>
          ) : (
            <ul className="space-y-1.5 list-none p-0 m-0">
              {state.lessonHistory.slice(0, 6).map((h) => (
                <li key={h.lessonId} className="lab-elevated p-2 flex justify-between">
                  <span>{h.title}</span>
                  <span className="text-[var(--text-muted)]">{new Date(h.visitedAt).toLocaleTimeString()}</span>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
};
