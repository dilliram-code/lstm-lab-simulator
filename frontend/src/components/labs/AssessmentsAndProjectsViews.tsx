import React, { useMemo, useRef, useState } from 'react';
import { Award, Check, CheckCircle2, Copy, RotateCcw, X } from 'lucide-react';
import { useLab } from '../../context/LabContext';
import { CAPSTONE_PROJECTS } from '../../data/applicationsAndProjectsData';
import { ASSESSMENT_QUESTIONS } from '../../data/assessmentsData';
import { ExplanationLevel } from '../../types/lab';

// ============================================================================
// PART 15: QUIZZES, ASSESSMENTS & CONCEPT MASTERY
// ============================================================================
export const AssessmentsView: React.FC = () => {
  const { state, recordAssessmentResult, navigateTo } = useLab();
  const [tier, setTier] = useState<'all' | ExplanationLevel>('all');
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [submitted, setSubmitted] = useState(false);

  const certDialogRef = useRef<HTMLDialogElement>(null);

  const questions = useMemo(
    () => (tier === 'all' ? ASSESSMENT_QUESTIONS : ASSESSMENT_QUESTIONS.filter((q) => q.difficulty === tier)),
    [tier]
  );

  const isCorrect = (q: (typeof ASSESSMENT_QUESTIONS)[number], given?: string): boolean => {
    if (!given) return false;
    if (q.type === 'numerical' && q.numericTolerance !== undefined) {
      const g = parseFloat(given.trim());
      const c = parseFloat(q.correctAnswer);
      return Number.isFinite(g) && Math.abs(g - c) <= q.numericTolerance;
    }
    return given.trim().toLowerCase() === q.correctAnswer.trim().toLowerCase();
  };

  const handleSubmit = () => {
    setSubmitted(true);
    let score = 0;
    const conceptHits: Record<string, { pass: number; total: number }> = {};

    for (const q of questions) {
      const ok = isCorrect(q, answers[q.id]);
      if (ok) score++;
      const entry = conceptHits[q.concept] || { pass: 0, total: 0 };
      entry.total++;
      if (ok) entry.pass++;
      conceptHits[q.concept] = entry;
    }

    const deltas: Record<string, number> = {};
    for (const [c, stat] of Object.entries(conceptHits)) {
      deltas[c] = Math.round((stat.pass / stat.total) * 100);
    }
    recordAssessmentResult(tier, score, questions.length, deltas);
  };

  const handleRetry = () => {
    setAnswers({});
    setSubmitted(false);
  };

  const scoreCount = questions.filter((q) => isCorrect(q, answers[q.id])).length;
  const masteryValues = Object.values(state.conceptMastery);
  const overallMastery = masteryValues.length
    ? Math.round(masteryValues.reduce((a, b) => a + b, 0) / masteryValues.length)
    : 0;
  const weakConcepts = Object.entries(state.conceptMastery)
    .filter(([, pct]) => pct < 65)
    .sort((a, b) => a[1] - b[1]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Assessments & Concept Mastery</h1>
          <p className="text-sm text-[var(--text-secondary)]">
            Demonstrate genuine mastery across conceptual, formula, numerical, debugging, and code-completion challenges.
            Opening lessons alone does not grant concept mastery!
          </p>
        </div>
        <button
          type="button"
          onClick={() => certDialogRef.current?.showModal()}
          className="inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-amber-500 text-slate-950 font-bold text-xs"
        >
          <Award className="w-4 h-4" />
          <span>View Mastery Certificate ({overallMastery}%)</span>
        </button>
      </div>

      {/* Concept Mastery Overview */}
      <section className="lab-card p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-base font-bold">Mastery by Concept</h2>
          {weakConcepts.length > 0 && (
            <span className="text-xs text-amber-300">
              Recommended drill: Focus on <strong>{weakConcepts[0][0]}</strong> ({weakConcepts[0][1]}%)
            </span>
          )}
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
          {Object.entries(state.conceptMastery).map(([concept, pct]) => (
            <div key={concept} className="lab-elevated p-3 space-y-1">
              <div className="flex justify-between text-xs">
                <span className="font-semibold">{concept}</span>
                <span className="font-mono font-bold">{pct}%</span>
              </div>
              <div className="h-1.5 rounded-full bg-[var(--bg-canvas)] overflow-hidden">
                <div
                  className={`h-full ${pct >= 80 ? 'bg-emerald-500' : pct >= 55 ? 'bg-cyan-500' : 'bg-amber-500'}`}
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Tier Filter */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex gap-1.5 text-xs">
          {(['all', 'beginner', 'intermediate', 'advanced'] as const).map((t) => (
            <button
              key={t}
              type="button"
              onClick={() => {
                setTier(t);
                setSubmitted(false);
              }}
              className={`px-3 py-1.5 rounded-lg capitalize font-semibold ${
                tier === t
                  ? 'bg-[var(--accent-blue)] text-white'
                  : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
              }`}
            >
              {t === 'all' ? `All Tiers (${ASSESSMENT_QUESTIONS.length})` : `${t} Tier`}
            </button>
          ))}
        </div>

        <div className="flex gap-2">
          {submitted && (
            <button
              type="button"
              onClick={handleRetry}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs font-semibold"
            >
              <RotateCcw className="w-3.5 h-3.5" /> Retry Quiz
            </button>
          )}
          <button
            type="button"
            onClick={handleSubmit}
            className="px-4 py-1.5 rounded-lg bg-[var(--accent-green)] text-slate-950 text-xs font-bold"
          >
            Evaluate Answers ({Object.keys(answers).length}/{questions.length})
          </button>
        </div>
      </div>

      {submitted && (
        <div className="p-4 rounded-xl border border-[var(--accent-cyan)] bg-[var(--glow-cyan)] flex flex-wrap items-center justify-between gap-2 text-sm">
          <div>
            <strong>Assessment Score: {scoreCount} / {questions.length}</strong> (
            {Math.round((scoreCount / questions.length) * 100)}%)
          </div>
          <span className="text-xs text-[var(--text-secondary)]">
            Concept Mastery scores have been updated automatically!
          </span>
        </div>
      )}

      {/* Question Cards */}
      <div className="space-y-4">
        {questions.map((q, idx) => {
          const given = answers[q.id] || '';
          const ok = submitted && isCorrect(q, given);
          return (
            <div key={q.id} className="lab-card p-5 space-y-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="font-mono font-bold text-[var(--accent-cyan)]">Q{idx + 1}</span>
                  <span className="px-2 py-0.5 rounded bg-[var(--bg-elevated)] uppercase text-[10px]">{q.type}</span>
                  <span className="px-2 py-0.5 rounded bg-[var(--bg-elevated)] capitalize text-[10px]">{q.difficulty}</span>
                </div>
                <span className="text-[11px] text-[var(--text-muted)]">Concept: {q.concept}</span>
              </div>

              <p className="text-sm font-semibold m-0">{q.prompt}</p>

              {q.codeSnippet && (
                <pre className="p-3 rounded-lg bg-[#060b18] text-slate-200 font-mono text-xs overflow-x-auto m-0">
                  {q.codeSnippet}
                </pre>
              )}

              {q.matchPairs && (
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                  {q.matchPairs.map((mp) => (
                    <div key={mp.left} className="lab-elevated p-2">
                      <strong>{mp.left}</strong> → {mp.right}
                    </div>
                  ))}
                </div>
              )}

              {q.options ? (
                <div className="grid grid-cols-1 gap-2">
                  {q.options.map((opt) => (
                    <button
                      key={opt}
                      type="button"
                      disabled={submitted}
                      onClick={() => setAnswers((prev) => ({ ...prev, [q.id]: opt }))}
                      className={`p-2.5 rounded-lg border text-left transition-colors ${
                        given === opt
                          ? submitted
                            ? opt === q.correctAnswer
                              ? 'border-emerald-500 bg-emerald-500/15 text-emerald-200'
                              : 'border-rose-500 bg-rose-500/15 text-rose-200'
                            : 'border-[var(--accent-blue)] bg-[var(--glow-blue)]'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]'
                      }`}
                    >
                      {opt}
                    </button>
                  ))}
                </div>
              ) : (
                <input
                  aria-label={`Answer for question ${idx + 1}`}
                  disabled={submitted}
                  value={given}
                  onChange={(e) => setAnswers((prev) => ({ ...prev, [q.id]: e.target.value }))}
                  placeholder="Type your numerical or text answer..."
                  className="w-full max-w-md px-3 py-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
                />
              )}

              {!submitted && <div className="text-[11px] text-[var(--text-muted)]">Hint: {q.hint}</div>}

              {submitted && (
                <div className={`p-3 rounded-lg ${ok ? 'bg-emerald-500/15 text-emerald-200' : 'bg-rose-500/15 text-rose-200'}`}>
                  <strong>{ok ? 'Correct!' : `Incorrect (Expected: ${q.correctAnswer}).`}</strong> {q.explanation}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Certificate Modal */}
      <dialog ref={certDialogRef} aria-labelledby="cert-title">
        <div className="p-6 space-y-4">
          <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-3">
            <h1 id="cert-title" className="text-lg font-bold">LSTM Virtual Lab Mastery Certificate</h1>
            <button type="button" onClick={() => certDialogRef.current?.close()} className="p-1.5 rounded-lg hover:bg-[var(--bg-elevated)]" aria-label="Close certificate">
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="p-6 rounded-xl border-2 border-amber-400/60 bg-gradient-to-br from-slate-900 to-blue-950 text-center space-y-3">
            <Award className="w-10 h-10 text-amber-400 mx-auto" />
            <div className="text-xs uppercase tracking-widest text-amber-300">Certificate of Demonstrated Understanding</div>
            <div className="text-2xl font-bold text-white">{state.userName}</div>
            <p className="text-xs text-slate-300 max-w-md mx-auto">
              Overall Concept Mastery: <strong>{overallMastery}%</strong> · Lessons Completed: <strong>{state.completedLessons.length}</strong> · Projects Completed: <strong>{state.completedProjects.length}/7</strong>
            </p>
            {overallMastery >= 70 ? (
              <div className="inline-block px-4 py-1.5 rounded-full bg-emerald-500/20 text-emerald-300 text-xs font-bold">
                UNLOCKED — Mastery Threshold (70%+) Achieved!
              </div>
            ) : (
              <div className="space-y-2">
                <div className="text-xs text-amber-300">
                  Reach at least 70% overall concept mastery across assessments to unlock official completion status.
                </div>
                <button
                  type="button"
                  onClick={() => {
                    certDialogRef.current?.close();
                    navigateTo('assessments');
                  }}
                  className="px-3 py-1.5 rounded-lg bg-[var(--accent-blue)] text-white text-xs font-semibold"
                >
                  Continue Assessments
                </button>
              </div>
            )}
          </div>
        </div>
      </dialog>
    </div>
  );
};

// ============================================================================
// PART 22: CAPSTONE PROJECTS (7 GUIDED + FINAL INDEPENDENT CHALLENGE)
// ============================================================================
export const ProjectsView: React.FC = () => {
  const { state, markProjectComplete, navigateTo } = useLab();
  const [selIdx, setSelIdx] = useState(0);
  const [copied, setCopied] = useState(false);
  const [capstoneChecklist, setCapstoneChecklist] = useState<Record<string, boolean>>({});

  const proj = CAPSTONE_PROJECTS[selIdx];
  const isDone = state.completedProjects.includes(proj.id);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Capstone Projects Laboratory (7 Guided + Final Challenge)</h1>
        <p className="text-sm text-[var(--text-secondary)]">
          Complete end-to-end engineering projects from NumPy-from-scratch to Bidirectional and GRU benchmarks.
        </p>
      </div>

      <div className="flex flex-wrap gap-1.5">
        {CAPSTONE_PROJECTS.map((p, i) => {
          const done = state.completedProjects.includes(p.id);
          return (
            <button
              key={p.id}
              type="button"
              onClick={() => setSelIdx(i)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold border flex items-center gap-1.5 ${
                selIdx === i
                  ? 'bg-[var(--accent-blue)] text-white border-transparent'
                  : done
                    ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                    : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)]'
              }`}
            >
              {done && <CheckCircle2 className="w-3 h-3" />}
              <span>Project {p.number}: {p.title}</span>
            </button>
          );
        })}
      </div>

      <article className="lab-card p-5 space-y-5 text-xs leading-relaxed">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="text-[11px] uppercase font-bold text-[var(--accent-cyan)]">
              Project {proj.number} · {proj.difficulty}
            </span>
            <h2 className="text-xl font-bold mt-0.5">{proj.title}</h2>
          </div>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => navigateTo('coding-lab')}
              className="px-3 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] font-semibold"
            >
              Test in Python Coding Lab
            </button>
            <button
              type="button"
              onClick={() => markProjectComplete(proj.id)}
              className={`inline-flex items-center gap-1 px-3.5 py-1.5 rounded-lg font-semibold ${
                isDone ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40' : 'bg-[var(--accent-green)] text-slate-950'
              }`}
            >
              <CheckCircle2 className="w-3.5 h-3.5" />
              <span>{isDone ? 'Project Completed' : 'Mark Complete'}</span>
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="lab-elevated p-3.5 space-y-1">
            <div className="font-bold text-[var(--accent-cyan)]">Problem Statement</div>
            <p className="m-0 text-[var(--text-secondary)]">{proj.problemStatement}</p>
          </div>
          <div className="lab-elevated p-3.5 space-y-1">
            <div className="font-bold text-[var(--accent-cyan)]">Dataset & Prerequisites</div>
            <p className="m-0 text-[var(--text-secondary)]"><strong>Dataset:</strong> {proj.dataset}</p>
            <p className="m-0 text-[var(--text-muted)]"><strong>Prereqs:</strong> {proj.prerequisites.join(', ')}</p>
          </div>
          <div className="lab-elevated p-3.5 space-y-1">
            <div className="font-bold text-[var(--accent-cyan)]">Learning Objectives</div>
            <ul className="list-disc pl-4 m-0 space-y-0.5">
              {proj.objectives.map((o) => <li key={o}>{o}</li>)}
            </ul>
          </div>
          <div className="lab-elevated p-3.5 space-y-1">
            <div className="font-bold text-[var(--accent-cyan)]">Architecture & Implementation Steps</div>
            <div className="font-mono text-[11px] mb-1">{proj.architecture}</div>
            <ol className="list-decimal pl-4 m-0 space-y-0.5">
              {proj.steps.map((s) => <li key={s}>{s}</li>)}
            </ol>
          </div>
        </div>

        <div className="space-y-2">
          <div className="flex justify-between items-center">
            <span className="font-bold text-[var(--accent-cyan)]">Complete Reference Code</span>
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(proj.completeCode);
                setCopied(true);
                setTimeout(() => setCopied(false), 1200);
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              {copied ? 'Copied' : 'Copy Code'}
            </button>
          </div>
          <pre className="p-3.5 rounded-xl bg-[#060b18] text-slate-200 font-mono text-xs overflow-x-auto m-0">
            {proj.completeCode}
          </pre>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="lab-elevated p-3.5"><strong>Evaluation:</strong> {proj.evaluation}</div>
          <div className="lab-elevated p-3.5"><strong>Expected Results:</strong> {proj.expectedResults}</div>
          <div className="lab-elevated p-3.5"><strong>Interpretation:</strong> {proj.interpretation}</div>
        </div>

        <div className="lab-elevated p-3.5">
          <strong>Extension Challenges:</strong>
          <ul className="list-disc pl-4 mt-1 mb-0 space-y-0.5">
            {proj.extensions.map((e) => <li key={e}>{e}</li>)}
          </ul>
        </div>
      </article>

      {/* Final Independent Capstone Design Assessment */}
      <section className="lab-card p-5 space-y-3 border-l-4 border-l-[var(--accent-violet)] text-xs">
        <h2 className="text-base font-bold text-[var(--accent-violet)]">
          Final Independent Capstone Challenge: Design, Implement & Evaluate Your Own LSTM
        </h2>
        <p className="text-[var(--text-secondary)] m-0">
          Independently combine the Visual NN Builder, Training Lab, and Python Coding Lab to solve an end-to-end sequence problem:
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          {[
            '1. Define sequence problem, horizon, and leakage-free chronological split',
            '2. Design & validate architecture in NN Builder (specify tensor shapes)',
            '3. Train model in Training Lab or Python Sandbox with gradient clipping',
            '4. Evaluate MAE, RMSE, R², residuals, and compare against a GRU/RNN baseline',
          ].map((item) => (
            <label key={item} className="flex items-center gap-2 p-2.5 rounded-lg bg-[var(--bg-elevated)] cursor-pointer">
              <input
                type="checkbox"
                checked={Boolean(capstoneChecklist[item])}
                onChange={(e) => setCapstoneChecklist((prev) => ({ ...prev, [item]: e.target.checked }))}
              />
              <span>{item}</span>
            </label>
          ))}
        </div>
      </section>
    </div>
  );
};
