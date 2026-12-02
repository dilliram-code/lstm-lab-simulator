import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Bookmark,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Compass,
  Lightbulb,
  Pause,
  Play,
  RotateCcw,
  Save,
  StepForward,
} from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useLab } from '../../context/LabContext';
import { getLessonsByModule } from '../../data/curriculumIndex';
import {
  lstmStep,
  relu,
  rnnForwardSequence,
  sigmoid,
  tanhAct,
  createPresetLSTM,
} from '../../math/lstmEngine';
import { Lesson, TeachingMode } from '../../types/lab';
import { KaTeXBlock, RichMathText } from '../common/KaTeXBlock';

// ============================================================================
// Module 1 Interactive Companion: Simple Neural Network & Activation Explorer
// ============================================================================
const SimpleNeuronLab: React.FC = () => {
  const [x1, setX1] = useState(0.8);
  const [x2, setX2] = useState(-0.4);
  const [w1, setW1] = useState(0.7);
  const [w2, setW2] = useState(0.5);
  const [bias, setBias] = useState(0.2);
  const [act, setAct] = useState<'sigmoid' | 'tanh' | 'relu'>('sigmoid');

  const z = w1 * x1 + w2 * x2 + bias;
  const output = act === 'sigmoid' ? sigmoid(z) : act === 'tanh' ? tanhAct(z) : relu(z);

  const curveData = useMemo(() => {
    const pts = [];
    for (let i = -5; i <= 5; i += 0.5) {
      pts.push({
        z: i,
        sigmoid: Number(sigmoid(i).toFixed(3)),
        tanh: Number(tanhAct(i).toFixed(3)),
        relu: Number(relu(i).toFixed(3)),
      });
    }
    return pts;
  }, []);

  return (
    <section className="lab-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-bold">Module 1 Interactive Activity: Live Artificial Neuron Sandbox</h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Adjust inputs, weights, bias, and activation function to observe exact neuron computation{' '}
            <code>y = φ(w1·x1 + w2·x2 + b)</code>.
          </p>
        </div>
        <div className="flex gap-1.5">
          {(['sigmoid', 'tanh', 'relu'] as const).map((fn) => (
            <button
              key={fn}
              type="button"
              onClick={() => setAct(fn)}
              className={`px-3 py-1 rounded-lg text-xs font-semibold uppercase ${
                act === fn
                  ? 'btn-cyan'
                  : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
              }`}
            >
              {fn}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="lab-elevated p-4 space-y-3 text-xs">
          {[
            { label: 'Input x₁', val: x1, set: setX1, min: -2, max: 2 },
            { label: 'Input x₂', val: x2, set: setX2, min: -2, max: 2 },
            { label: 'Weight w₁', val: w1, set: setW1, min: -2, max: 2 },
            { label: 'Weight w₂', val: w2, set: setW2, min: -2, max: 2 },
            { label: 'Bias b', val: bias, set: setBias, min: -2, max: 2 },
          ].map((ctrl) => (
            <div key={ctrl.label} className="space-y-1">
              <div className="flex justify-between">
                <span className="font-medium">{ctrl.label}</span>
                <span className="font-mono font-bold">{ctrl.val.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={ctrl.min}
                max={ctrl.max}
                step={0.05}
                value={ctrl.val}
                onChange={(e) => ctrl.set(parseFloat(e.target.value))}
                className="w-full"
                aria-label={ctrl.label}
              />
            </div>
          ))}

          <div className="pt-2 border-t border-[var(--border-subtle)] grid grid-cols-2 gap-2">
            <div className="p-2.5 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)]">
              <div className="text-[11px] text-[var(--text-muted)]">Pre-activation z</div>
              <div className="text-base font-mono font-bold">{z.toFixed(4)}</div>
            </div>
            <div className="p-2.5 rounded-lg bg-[var(--bg-surface)] border border-[var(--accent-cyan)]">
              <div className="text-[11px] text-[var(--text-muted)]">{act}(z) Output</div>
              <div className="text-base font-mono font-bold text-[var(--accent-cyan)]">{output.toFixed(4)}</div>
            </div>
          </div>
        </div>

        <div className="lab-elevated p-4">
          <div className="text-xs font-semibold mb-2">Activation Function Comparison Curve</div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curveData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                <XAxis dataKey="z" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-strong)', color: 'var(--text-primary)', fontSize: 12 }} />
                <Line type="monotone" dataKey="sigmoid" stroke="#22d3ee" strokeWidth={act === 'sigmoid' ? 3 : 1.5} dot={false} />
                <Line type="monotone" dataKey="tanh" stroke="#a78bfa" strokeWidth={act === 'tanh' ? 3 : 1.5} dot={false} />
                <Line type="monotone" dataKey="relu" stroke="#34d399" strokeWidth={act === 'relu' ? 3 : 1.5} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </section>
  );
};

// ============================================================================
// Module 2 Interactive Companion: 5-Step RNN Lab + RNN vs LSTM Decay Comparison
// ============================================================================
const InteractiveRNNLab: React.FC = () => {
  const [inputs, setInputs] = useState<number[]>([1.0, 0.2, -0.3, 0.1, 0.0]);
  const [wHH, setWHH] = useState(0.55);
  const [stepIdx, setStepIdx] = useState(5);
  const [running, setRunning] = useState(false);

  const traces = useMemo(() => {
    return rnnForwardSequence(
      inputs.map((v) => [v]),
      {
        inputSize: 1,
        hiddenSize: 1,
        outputSize: 1,
        W_hh: [[wHH]],
        W_xh: [[0.85]],
        b_h: [0.0],
        W_hy: [[1.2]],
        b_y: [0.0],
      }
    );
  }, [inputs, wHH]);

  // Long-range retention comparison: impulse at t=1 followed by zeros
  const comparisonData = useMemo(() => {
    const seq = Array.from({ length: 12 }, (_, i) => [i === 0 ? 1.0 : 0.0]);
    const rnnT = rnnForwardSequence(seq, {
      inputSize: 1,
      hiddenSize: 1,
      outputSize: 1,
      W_hh: [[0.55]],
      W_xh: [[0.9]],
      b_h: [0],
      W_hy: [[1]],
      b_y: [0],
    });
    const lstmPreset = createPresetLSTM(1, 1);
    // Configure forget bias high to demonstrate memory preservation
    lstmPreset.weights.forget.b = [2.6];
    let h = [0];
    let c = [0];
    const pts = [];
    for (let t = 0; t < 12; t++) {
      const tr = lstmStep({ x_t: seq[t], h_prev: h, C_prev: c, weights: lstmPreset.weights });
      h = tr.h_t;
      c = tr.C_t;
      pts.push({
        step: `t=${t + 1}`,
        rnnHidden: Number(Math.abs(rnnT[t].h_t[0]).toFixed(4)),
        lstmCell: Number(Math.abs(c[0]).toFixed(4)),
      });
    }
    return pts;
  }, []);

  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => {
      setStepIdx((prev) => {
        if (prev >= 5) {
          setRunning(false);
          return 5;
        }
        return prev + 1;
      });
    }, 700);
    return () => window.clearInterval(id);
  }, [running]);

  return (
    <section className="lab-card p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-base font-bold">Module 2 Interactive RNN Laboratory (5 Time Steps)</h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Enter sequence values x₁..x₅, execute one step at a time or all 5 steps, and inspect hidden states{' '}
            <code>h_t = tanh(W_hh·h_(t-1) + W_xh·x_t)</code>.
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          <button
            type="button"
            onClick={() => setStepIdx((s) => Math.min(5, s + 1))}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs font-medium"
          >
            <StepForward className="w-3.5 h-3.5" />
            Step
          </button>
          <button
            type="button"
            onClick={() => {
              if (stepIdx >= 5) setStepIdx(1);
              setRunning(!running);
            }}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--accent-blue)] text-white text-xs font-medium"
          >
            {running ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {running ? 'Pause' : 'Run All'}
          </button>
          <button
            type="button"
            onClick={() => {
              setRunning(false);
              setStepIdx(1);
            }}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs font-medium"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset
          </button>
        </div>
      </div>

      {/* Inputs and Recurrent Weight Slider */}
      <div className="grid grid-cols-2 sm:grid-cols-6 gap-2 items-end">
        {inputs.map((val, idx) => (
          <div key={idx}>
            <label htmlFor={`rnn-x-${idx}`} className="block text-[11px] font-medium mb-1">
              x_{idx + 1}
            </label>
            <input
              id={`rnn-x-${idx}`}
              type="number"
              step={0.1}
              value={val}
              onChange={(e) => {
                const next = [...inputs];
                next[idx] = parseFloat(e.target.value) || 0;
                setInputs(next);
              }}
              className="w-full px-2 py-1.5 text-xs font-mono rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
            />
          </div>
        ))}
        <div>
          <label htmlFor="rnn-whh" className="block text-[11px] font-medium mb-1">
            W_hh = {wHH.toFixed(2)}
          </label>
          <input
            id="rnn-whh"
            type="range"
            min={-1.2}
            max={1.2}
            step={0.05}
            value={wHH}
            onChange={(e) => setWHH(parseFloat(e.target.value))}
            className="w-full"
          />
        </div>
      </div>

      {/* Unrolled 5-Step Diagram */}
      <div className="overflow-x-auto pb-2">
        <div className="min-w-[640px] flex items-center justify-between gap-2">
          {traces.map((tr, idx) => {
            const active = idx < stepIdx;
            return (
              <React.Fragment key={tr.t}>
                <div
                  className={`flex-1 p-3 rounded-xl border text-xs transition-all ${
                    active
                      ? 'border-[var(--accent-cyan)] bg-[var(--bg-elevated)] shadow-sm'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] opacity-45'
                  }`}
                >
                  <div className="font-bold text-[var(--accent-cyan)] mb-1">Step t={tr.t}</div>
                  <div className="font-mono text-[11px]">x_{tr.t} = {tr.x_t[0].toFixed(2)}</div>
                  <div className="font-mono text-[11px] text-[var(--accent-blue)]">
                    h_{tr.t} = {active ? tr.h_t[0].toFixed(4) : '—'}
                  </div>
                  <div className="font-mono text-[11px] text-[var(--accent-green)]">
                    y_{tr.t} = {active ? tr.y_t[0].toFixed(4) : '—'}
                  </div>
                </div>
                {idx < 4 && (
                  <div className="text-[var(--accent-blue)] font-mono text-xs shrink-0" aria-hidden="true">
                    →
                  </div>
                )}
              </React.Fragment>
            );
          })}
        </div>
      </div>

      {/* Animated RNN vs LSTM Long-Term Memory Comparison */}
      <div className="lab-elevated p-4">
        <div className="text-xs font-bold mb-1">
          Why Simple RNNs Struggle with Long-Term Dependencies (Impulse at t=1 followed by zeros)
        </div>
        <p className="text-[11px] text-[var(--text-secondary)] mb-2">
          Notice how the Vanilla RNN hidden state vanishes toward 0 by t=7, while the LSTM Cell State preserves the t=1 signal cleanly!
        </p>
        <div className="h-44">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={comparisonData}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
              <XAxis dataKey="step" stroke="#94a3b8" tick={{ fontSize: 11 }} />
              <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
              <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 12 }} />
              <Line type="monotone" dataKey="rnnHidden" name="Simple RNN |h_t|" stroke="#fb7185" strokeWidth={2.5} />
              <Line type="monotone" dataKey="lstmCell" name="LSTM |C_t| (f_t ≈ 0.93)" stroke="#22d3ee" strokeWidth={2.5} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
};

// ============================================================================
// Module 3 Interactive Companion: Memory Notebook Analogy
// ============================================================================
const MemoryNotebookAnalogy: React.FC = () => {
  const [prevNote, setPrevNote] = useState(0.8);
  const [forgetVal, setForgetVal] = useState(0.75);
  const [inputVal, setInputVal] = useState(0.6);
  const [candidateVal, setCandidateVal] = useState(0.5);
  const [outputVal, setOutputVal] = useState(0.85);

  const retained = forgetVal * prevNote;
  const added = inputVal * candidateVal;
  const updatedCell = retained + added;
  const exposedHidden = outputVal * tanhAct(updatedCell);

  return (
    <section className="lab-card p-5 space-y-4">
      <div>
        <h2 className="text-base font-bold">Module 3 Interactive Analogy: The LSTM Memory Notebook</h2>
        <p className="text-xs text-[var(--text-secondary)]">
          Control how old memory is erased, new notes are written, and current answers are spoken.{' '}
          <strong className="tone-amber">
            Educational Note: This notebook metaphor illustrates the intuition; real LSTM cells execute learned
            continuous vector arithmetic rather than storing discrete text.
          </strong>
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
        <div className="lab-elevated p-4 space-y-3">
          {[
            { label: 'Old Notebook Memory C_(t-1)', val: prevNote, set: setPrevNote, min: -1, max: 1 },
            { label: 'Eraser Strength (1 - f_t) -> Retain f_t', val: forgetVal, set: setForgetVal, min: 0, max: 1 },
            { label: 'Pen Gate (Input i_t)', val: inputVal, set: setInputVal, min: 0, max: 1 },
            { label: 'New Draft Note (Candidate C_tilde)', val: candidateVal, set: setCandidateVal, min: -1, max: 1 },
            { label: 'Spokesperson Gate (Output o_t)', val: outputVal, set: setOutputVal, min: 0, max: 1 },
          ].map((s) => (
            <div key={s.label}>
              <div className="flex justify-between mb-0.5">
                <span>{s.label}</span>
                <span className="font-mono font-bold">{s.val.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={s.min}
                max={s.max}
                step={0.05}
                value={s.val}
                onChange={(e) => s.set(parseFloat(e.target.value))}
                className="w-full"
                aria-label={s.label}
              />
            </div>
          ))}
        </div>

        <div className="lab-elevated p-4 space-y-2.5 flex flex-col justify-center">
          <div className="p-2.5 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] flex justify-between">
            <span>1. Retained Old Note (f_t · C_(t-1))</span>
            <span className="font-mono font-bold tone-amber">{retained.toFixed(4)}</span>
          </div>
          <div className="p-2.5 rounded-lg bg-[var(--bg-surface)] border border-[var(--border-subtle)] flex justify-between">
            <span>2. Added New Note (i_t · C_tilde)</span>
            <span className="font-mono font-bold tone-emerald">{added.toFixed(4)}</span>
          </div>
          <div className="p-2.5 rounded-lg bg-[var(--bg-surface)] border border-[var(--accent-cyan)] flex justify-between">
            <span className="font-semibold">3. Updated Notebook C_t</span>
            <span className="font-mono font-bold text-[var(--accent-cyan)]">{updatedCell.toFixed(4)}</span>
          </div>
          <div className="p-2.5 rounded-lg bg-[var(--bg-surface)] border border-[var(--accent-violet)] flex justify-between">
            <span className="font-semibold">4. Spoken Output h_t = o_t · tanh(C_t)</span>
            <span className="font-mono font-bold text-[var(--accent-violet)]">{exposedHidden.toFixed(4)}</span>
          </div>
        </div>
      </div>
    </section>
  );
};

// ============================================================================
// Main Lesson Delivery View (All 19 Sections + 4 Teaching Modes)
// ============================================================================
export const LessonModuleView: React.FC<{
  moduleId: Lesson['moduleId'];
}> = ({ moduleId }) => {
  const {
    state,
    navigateTo,
    setExplanationLevel,
    setTeachingMode,
    markLessonComplete,
    recordKnowledgeCheck,
    toggleBookmark,
    saveEquation,
  } = useLab();

  const lessons = useMemo(() => getLessonsByModule(moduleId), [moduleId]);
  const activeLesson =
    lessons.find((l) => l.id === state.currentLessonId) || lessons[0];

  const [guidedStep, setGuidedStep] = useState(0);
  const [selectedChoice, setSelectedChoice] = useState<Record<string, number>>({});
  const [showSolution, setShowSolution] = useState(false);

  useEffect(() => {
    setGuidedStep(0);
    setShowSolution(false);
  }, [activeLesson.id]);

  const isCompleted = state.completedLessons.includes(activeLesson.id);
  const isBookmarked = state.bookmarks.some(
    (b) => b.section === moduleId && b.lessonId === activeLesson.id
  );

  const currentIdx = lessons.findIndex((l) => l.id === activeLesson.id);
  const prevLesson = currentIdx > 0 ? lessons[currentIdx - 1] : null;
  const nextLesson = currentIdx < lessons.length - 1 ? lessons[currentIdx + 1] : null;

  const guidedBlocks = [
    { title: '1. Concept Introduction', body: activeLesson.conceptIntroduction },
    { title: '2. Intuition & Core Explanation', body: activeLesson.beginnerExplanation },
    { title: '3. Technical Mechanism', body: activeLesson.technicalExplanation },
    { title: '4. Mathematical Formulation', body: activeLesson.mathematicalExplanation },
    { title: '5. Worked Numerical Example', body: `${activeLesson.workedExample.setup} → ${activeLesson.workedExample.result}` },
  ];

  return (
    <div className="space-y-6">
      {/* Module Header + Lesson Selector Strip */}
      <div className="lab-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-xs font-semibold text-[var(--accent-cyan)] uppercase tracking-wider">
              {activeLesson.moduleName} ({lessons.length} Lessons)
            </div>
            <h1 className="text-xl sm:text-2xl font-bold mt-0.5">
              Lesson {activeLesson.lessonNumber}: {activeLesson.title}
            </h1>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] px-2.5 py-1 rounded-full bg-[var(--bg-elevated)] border border-[var(--border-subtle)] capitalize">
              {activeLesson.difficulty}
            </span>
            <span className="text-[11px] px-2.5 py-1 rounded-full bg-[var(--bg-elevated)] border border-[var(--border-subtle)]">
              ~{activeLesson.estimatedMinutes} min
            </span>
            <button
              type="button"
              onClick={() =>
                toggleBookmark(
                  `${activeLesson.moduleName}: ${activeLesson.title}`,
                  moduleId,
                  activeLesson.id
                )
              }
              aria-pressed={isBookmarked}
              className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs border ${
                isBookmarked
                  ? 'badge-amber'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]'
              }`}
            >
              <Bookmark className="w-3.5 h-3.5" />
              <span>{isBookmarked ? 'Bookmarked' : 'Bookmark'}</span>
            </button>
          </div>
        </div>

        {/* Horizontal Lesson Pill Scroller */}
        <div className="flex gap-1.5 overflow-x-auto pb-1">
          {lessons.map((l) => {
            const done = state.completedLessons.includes(l.id);
            const active = l.id === activeLesson.id;
            return (
              <button
                key={l.id}
                type="button"
                onClick={() => navigateTo(moduleId, l.id)}
                className={`shrink-0 px-2.5 py-1.5 rounded-lg text-xs font-medium border flex items-center gap-1.5 ${
                  active
                    ? 'bg-[var(--accent-blue)] text-white border-transparent'
                    : done
                      ? 'badge-emerald'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]'
                }`}
              >
                {done && <CheckCircle2 className="w-3 h-3" />}
                <span>{l.lessonNumber}. {l.title}</span>
              </button>
            );
          })}
        </div>

        {/* Teaching Mode Switcher + Explanation Depth Switcher */}
        <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-[var(--border-subtle)]">
          <div className="flex flex-wrap items-center gap-1" role="tablist" aria-label="Teaching Mode">
            {([
              { id: 'guided', label: 'Guided Learning' },
              { id: 'visual', label: 'Visual Learning' },
              { id: 'mathematical', label: 'Mathematical' },
              { id: 'practical', label: 'Practical Learning' },
            ] as Array<{ id: TeachingMode; label: string }>).map((m) => (
              <button
                key={m.id}
                type="button"
                role="tab"
                aria-selected={state.teachingMode === m.id}
                onClick={() => setTeachingMode(m.id)}
                className={`px-3 py-1.5 rounded-lg text-xs font-semibold ${
                  state.teachingMode === m.id
                    ? 'btn-cyan'
                    : 'bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-1 text-xs">
            <span className="text-[var(--text-muted)] mr-1">Depth:</span>
            {(['beginner', 'intermediate', 'advanced'] as const).map((lvl) => (
              <button
                key={lvl}
                type="button"
                onClick={() => setExplanationLevel(lvl)}
                className={`px-2 py-1 rounded capitalize ${
                  state.explanationLevel === lvl
                    ? 'bg-[var(--accent-violet)] text-white font-semibold'
                    : 'bg-[var(--bg-elevated)] text-[var(--text-secondary)]'
                }`}
              >
                {lvl}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Mode-Specific Primary View + All 19 Structured Lesson Sections */}
      <article className="lab-card p-5 sm:p-6 space-y-6 text-sm leading-relaxed">
        {/* Prerequisites & Learning Objectives */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="lab-elevated p-3.5 text-xs">
            <div className="font-bold text-[var(--text-muted)] uppercase mb-1">Prerequisites</div>
            <ul className="list-disc pl-4 space-y-0.5 m-0">
              {activeLesson.prerequisites.map((p) => (
                <li key={p}>{p}</li>
              ))}
            </ul>
          </div>
          <div className="lab-elevated p-3.5 text-xs">
            <div className="font-bold text-[var(--accent-cyan)] uppercase mb-1">Learning Objectives</div>
            <ul className="list-disc pl-4 space-y-0.5 m-0">
              {activeLesson.learningObjectives.map((o) => (
                <li key={o}>{o}</li>
              ))}
            </ul>
          </div>
        </div>

        {/* Guided Mode Stepper */}
        {state.teachingMode === 'guided' && (
          <div className="p-4 rounded-xl border border-[var(--accent-cyan)] bg-[var(--bg-elevated)] space-y-3">
            <div className="flex items-center justify-between">
              <div className="text-xs font-bold uppercase text-[var(--accent-cyan)]">
                Guided Step {guidedStep + 1} of {guidedBlocks.length}
              </div>
              <div className="flex gap-1.5">
                <button
                  type="button"
                  disabled={guidedStep === 0}
                  onClick={() => setGuidedStep((s) => Math.max(0, s - 1))}
                  className="px-2.5 py-1 rounded border border-[var(--border-subtle)] text-xs disabled:opacity-40"
                >
                  Previous Step
                </button>
                <button
                  type="button"
                  disabled={guidedStep >= guidedBlocks.length - 1}
                  onClick={() => setGuidedStep((s) => Math.min(guidedBlocks.length - 1, s + 1))}
                  className="px-2.5 py-1 rounded bg-[var(--accent-blue)] text-white text-xs disabled:opacity-40"
                >
                  I Understand — Next Step
                </button>
              </div>
            </div>
            <h3 className="font-bold text-base">{guidedBlocks[guidedStep].title}</h3>
            <p className="text-sm text-[var(--text-secondary)]">
              <RichMathText text={guidedBlocks[guidedStep].body} />
            </p>
          </div>
        )}

        {/* Core Concept Intro & Level-Focused Explanations */}
        <section className="space-y-4">
          <div>
            <h2 className="text-base font-bold">Concept Introduction</h2>
            <p className="text-[var(--text-secondary)] mt-1">
              <RichMathText text={activeLesson.conceptIntroduction} />
            </p>
          </div>

          <div className="grid grid-cols-1 gap-3">
            <div
              className={`p-4 rounded-xl border ${
                state.explanationLevel === 'beginner'
                  ? 'border-emerald-500/60 bg-emerald-500/5'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]'
              }`}
            >
              <div className="text-xs font-bold tone-emerald uppercase mb-1">Beginner Explanation</div>
              <p className="text-sm m-0">
                <RichMathText text={activeLesson.beginnerExplanation} />
              </p>
            </div>

            <div
              className={`p-4 rounded-xl border ${
                state.explanationLevel === 'intermediate'
                  ? 'border-blue-500/60 bg-blue-500/5'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]'
              }`}
            >
              <div className="text-xs font-bold tone-blue uppercase mb-1">Technical Explanation</div>
              <p className="text-sm m-0">
                <RichMathText text={activeLesson.technicalExplanation} />
              </p>
            </div>

            <div
              className={`p-4 rounded-xl border ${
                state.explanationLevel === 'advanced' || state.teachingMode === 'mathematical'
                  ? 'border-violet-500/60 bg-violet-500/5'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]'
              }`}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-bold tone-violet uppercase">Mathematical Explanation</span>
                {activeLesson.mathFormulaLatex && (
                  <button
                    type="button"
                    onClick={() =>
                      saveEquation(
                        activeLesson.title,
                        activeLesson.mathFormulaLatex!,
                        activeLesson.conceptIntroduction
                      )
                    }
                    className="inline-flex items-center gap-1 text-[11px] tone-cyan hover:underline font-semibold"
                  >
                    <Save className="w-3 h-3" /> Save Equation
                  </button>
                )}
              </div>
              {activeLesson.mathFormulaLatex && (
                <div className="my-2 p-3 rounded-lg bg-[var(--bg-canvas)] border border-[var(--border-subtle)]">
                  <KaTeXBlock latex={activeLesson.mathFormulaLatex} displayMode />
                </div>
              )}
              <p className="text-sm m-0">
                <RichMathText text={activeLesson.mathematicalExplanation} />
              </p>
            </div>
          </div>
        </section>

        {/* Visual Demonstration & Recommended Lab CTA */}
        <section className="p-4 rounded-xl border border-[var(--accent-cyan)]/40 bg-[var(--glow-cyan)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <div className="text-xs font-bold uppercase tone-cyan">
              Visual Demonstration & Interactive Activity
            </div>
            <p className="text-xs mt-1 text-[var(--text-primary)] m-0">
              <RichMathText text={activeLesson.visualDemonstrationNote} />
            </p>
          </div>
          <button
            type="button"
            onClick={() => navigateTo(activeLesson.recommendedLab.section)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg btn-cyan font-semibold text-xs shrink-0"
          >
            <Compass className="w-3.5 h-3.5" />
            <span>{activeLesson.recommendedLab.label}</span>
          </button>
        </section>

        {/* Worked Example */}
        <section className="lab-elevated p-4 space-y-2">
          <h2 className="text-sm font-bold">{activeLesson.workedExample.title}</h2>
          <p className="text-xs text-[var(--text-secondary)] m-0">
            <RichMathText text={activeLesson.workedExample.setup} />
          </p>
          <ol className="list-decimal pl-5 text-xs space-y-1">
            {activeLesson.workedExample.steps.map((st, i) => (
              <li key={i} className="font-mono"><RichMathText text={st} /></li>
            ))}
          </ol>
          <div className="text-xs font-semibold tone-emerald">
            Result: <RichMathText text={activeLesson.workedExample.result} />
          </div>
        </section>

        {/* Real-World Connection, Misconceptions, Key Takeaways */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
          <div className="lab-elevated p-4 space-y-1.5">
            <div className="font-bold tone-blue uppercase">Real-World Connection</div>
            <p className="m-0 text-[var(--text-secondary)]">
              <RichMathText text={activeLesson.realWorldConnection} />
            </p>
          </div>
          <div className="lab-elevated p-4 space-y-1.5">
            <div className="font-bold tone-amber uppercase flex items-center gap-1">
              <AlertTriangle className="w-3.5 h-3.5" /> Common Misconceptions
            </div>
            <ul className="list-disc pl-4 space-y-1 m-0 text-[var(--text-secondary)]">
              {activeLesson.commonMisconceptions.map((m) => (
                <li key={m}><RichMathText text={m} /></li>
              ))}
            </ul>
          </div>
          <div className="lab-elevated p-4 space-y-1.5">
            <div className="font-bold tone-emerald uppercase flex items-center gap-1">
              <Lightbulb className="w-3.5 h-3.5" /> Key Takeaways
            </div>
            <ul className="list-disc pl-4 space-y-1 m-0 text-[var(--text-secondary)]">
              {activeLesson.keyTakeaways.map((k) => (
                <li key={k}><RichMathText text={k} /></li>
              ))}
            </ul>
          </div>
        </div>

        {/* Knowledge-Check Question */}
        {activeLesson.knowledgeChecks.map((kc) => {
          const picked = selectedChoice[kc.id];
          const answered = picked !== undefined;
          const correct = picked === kc.correctIndex;
          return (
            <section key={kc.id} className="p-4 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] space-y-3">
              <div className="text-xs font-bold uppercase tone-violet">Knowledge Check</div>
              <p className="font-semibold text-sm m-0">
                <RichMathText text={kc.question} />
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {kc.options.map((opt, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      setSelectedChoice((prev) => ({ ...prev, [kc.id]: idx }));
                      recordKnowledgeCheck(kc.id, idx === kc.correctIndex, activeLesson.conceptTags);
                    }}
                    className={`p-2.5 rounded-lg border text-left text-xs transition-colors ${
                      picked === idx
                        ? idx === kc.correctIndex
                          ? 'badge-emerald font-semibold'
                          : 'badge-rose font-semibold'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:border-[var(--accent-blue)]'
                    }`}
                  >
                    <RichMathText text={opt} />
                  </button>
                ))}
              </div>
              {answered && (
                <div className={`text-xs p-2.5 rounded-lg border ${correct ? 'badge-emerald' : 'badge-rose'}`}>
                  <strong>{correct ? 'Correct!' : 'Not quite.'}</strong> <RichMathText text={kc.explanation} />
                </div>
              )}
            </section>
          );
        })}

        {/* Practice Exercise */}
        <section className="lab-elevated p-4 space-y-2 text-xs">
          <div className="font-bold uppercase tone-cyan">Practice Exercise</div>
          <p className="text-sm m-0">
            <RichMathText text={activeLesson.practiceExercise.prompt} />
          </p>
          <p className="text-[var(--text-muted)] m-0">
            Hint: <RichMathText text={activeLesson.practiceExercise.hint} />
          </p>
          <button
            type="button"
            onClick={() => setShowSolution(!showSolution)}
            className="px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-surface)] font-semibold"
          >
            {showSolution ? 'Hide Solution' : 'Reveal Worked Solution'}
          </button>
          {showSolution && (
            <div className="p-3 rounded-lg bg-[var(--bg-surface)] border badge-emerald font-mono">
              <RichMathText text={activeLesson.practiceExercise.solution} />
            </div>
          )}
        </section>

        {/* Summary + Completion + Next Lesson Navigation */}
        <div className="pt-4 border-t border-[var(--border-subtle)] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <p className="text-xs text-[var(--text-secondary)] m-0 max-w-xl">
            <strong>Lesson Summary:</strong> <RichMathText text={activeLesson.summary} />
          </p>
          <div className="flex flex-wrap items-center gap-2 shrink-0">
            {prevLesson && (
              <button
                type="button"
                onClick={() => navigateTo(moduleId, prevLesson.id)}
                className="inline-flex items-center gap-1 px-3 py-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-xs font-medium"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
                Previous
              </button>
            )}
            <button
              type="button"
              onClick={() => markLessonComplete(activeLesson.id)}
              className={`inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg text-xs font-semibold ${
                isCompleted
                  ? 'badge-emerald border'
                  : 'btn-green'
              }`}
            >
              <CheckCircle2 className="w-3.5 h-3.5" />
              <span>{isCompleted ? 'Completed' : 'Mark Lesson Complete'}</span>
            </button>
            {nextLesson ? (
              <button
                type="button"
                onClick={() => {
                  markLessonComplete(activeLesson.id);
                  navigateTo(moduleId, nextLesson.id);
                }}
                className="inline-flex items-center gap-1 px-3.5 py-2 rounded-lg bg-[var(--accent-blue)] text-white text-xs font-semibold"
              >
                <span>Next Lesson</span>
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            ) : activeLesson.nextLessonId ? (
              <button
                type="button"
                onClick={() => {
                  markLessonComplete(activeLesson.id);
                  const nextMod =
                    moduleId === 'foundations' ? 'rnn' : moduleId === 'rnn' ? 'intro-lstm' : 'architecture';
                  navigateTo(nextMod, activeLesson.nextLessonId!);
                }}
                className="inline-flex items-center gap-1 px-3.5 py-2 rounded-lg btn-cyan text-xs font-semibold"
              >
                <span>Next Module</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            ) : null}
          </div>
        </div>
      </article>

      {/* Module-Specific Interactive Laboratory */}
      {moduleId === 'foundations' && <SimpleNeuronLab />}
      {moduleId === 'rnn' && <InteractiveRNNLab />}
      {moduleId === 'intro-lstm' && <MemoryNotebookAnalogy />}
    </div>
  );
};
