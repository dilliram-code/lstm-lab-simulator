import React, { useEffect, useMemo, useState } from 'react';
import { Pause, Play, RotateCcw, StepBack, StepForward } from 'lucide-react';
import { useLab } from '../../context/LabContext';
import { createPresetLSTM, lstmStep, LSTMWeights, Vector } from '../../math/lstmEngine';
import { KaTeXBlock } from '../common/KaTeXBlock';

const ANIMATION_STAGES = [
  { id: 1, title: 'Stage 1: Input x_t Arrives', desc: 'Current external observation vector x_t enters the cell.' },
  { id: 2, title: 'Stage 2: Previous Hidden h_(t-1) Arrives', desc: 'Working context h_(t-1) enters and concatenates with x_t into z_t.' },
  { id: 3, title: 'Stage 3: Previous Cell State C_(t-1) Enters', desc: 'Long-term memory C_(t-1) arrives along the upper conveyor.' },
  { id: 4, title: 'Stage 4: Forget Gate Activates', desc: 'f_t = σ(W_f z_t + b_f) computes retention fractions in (0, 1).' },
  { id: 5, title: 'Stage 5: Input Gate Activates', desc: 'i_t = σ(W_i z_t + b_i) determines how much new info to admit.' },
  { id: 6, title: 'Stage 6: Candidate Memory Generated', desc: 'C̃_t = tanh(W_C z_t + b_C) proposes signed updates in (-1, 1).' },
  { id: 7, title: 'Stage 7: Retained Memory Calculated', desc: 'f_t ⊙ C_(t-1) scales old memory (shrinking dims where f_t is small).' },
  { id: 8, title: 'Stage 8: New Information Added', desc: 'i_t ⊙ C̃_t scales candidate proposals before merging.' },
  { id: 9, title: 'Stage 9: Updated Cell State C_t Generated', desc: 'C_t = (f_t ⊙ C_(t-1)) + (i_t ⊙ C̃_t) updates the memory highway.' },
  { id: 10, title: 'Stage 10: Output Gate Activates', desc: 'o_t = σ(W_o z_t + b_o) decides which memory dims to expose.' },
  { id: 11, title: 'Stage 11: Hidden State h_t Generated', desc: 'h_t = o_t ⊙ tanh(C_t) computes the exposed working output.' },
  { id: 12, title: 'Stage 12: Information Moves to Step t+1', desc: 'Both C_t and h_t pass forward to the next time step.' },
];

const VectorBars: React.FC<{
  label: string;
  values: number[];
  colorClass?: string;
  signed?: boolean;
}> = ({ label, values, colorClass = 'bg-cyan-500', signed = false }) => (
  <div className="p-2.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] space-y-1.5">
    <div className="flex justify-between items-center text-[11px]">
      <span className="font-semibold">{label}</span>
      <span className="font-mono text-[var(--text-secondary)]">
        [{values.map((v) => v.toFixed(4)).join(', ')}]
      </span>
    </div>
    <div className="space-y-1">
      {values.map((v, idx) => {
        const mag = Math.min(100, Math.abs(v) * 65);
        return (
          <div key={idx} className="flex items-center gap-2 text-[10px] font-mono">
            <span className="w-5 text-[var(--text-muted)]">d{idx}</span>
            <div className="flex-1 h-2 rounded-full bg-[var(--bg-canvas)] overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${
                  signed && v < 0 ? 'bg-rose-500' : colorClass
                }`}
                style={{ width: `${mag}%` }}
              />
            </div>
            <span className="w-14 text-right">{v.toFixed(3)}</span>
          </div>
        );
      })}
    </div>
  </div>
);

export const CompactSideSimulator: React.FC = () => {
  const [xVal, setXVal] = useState(0.8);
  const [hPrev, setHPrev] = useState(0.4);
  const [cPrev, setCPrev] = useState(0.6);
  const [bf, setBf] = useState(0.2);
  const [bi, setBi] = useState(-0.1);
  const [bo, setBo] = useState(0.1);

  const trace = useMemo(() => {
    const p = createPresetLSTM(1, 1);
    p.weights.forget.b = [bf];
    p.weights.input.b = [bi];
    p.weights.output.b = [bo];
    return lstmStep({ x_t: [xVal], h_prev: [hPrev], C_prev: [cPrev], weights: p.weights });
  }, [xVal, hPrev, cPrev, bf, bi, bo]);

  return (
    <div className="space-y-3 text-xs">
      <div className="font-bold text-sm text-[var(--accent-cyan)]">Quick Side-by-Side LSTM Simulator (1D)</div>
      <p className="text-[11px] text-[var(--text-secondary)]">
        Manipulate inputs and gate biases live while reading any lesson.
      </p>
      {[
        { label: 'x_t', v: xVal, set: setXVal, min: -2, max: 2 },
        { label: 'h_(t-1)', v: hPrev, set: setHPrev, min: -1, max: 1 },
        { label: 'C_(t-1)', v: cPrev, set: setCPrev, min: -2, max: 2 },
        { label: 'Forget Bias b_f', v: bf, set: setBf, min: -4, max: 4 },
        { label: 'Input Bias b_i', v: bi, set: setBi, min: -4, max: 4 },
        { label: 'Output Bias b_o', v: bo, set: setBo, min: -4, max: 4 },
      ].map((c) => (
        <div key={c.label}>
          <div className="flex justify-between text-[11px]">
            <span>{c.label}</span>
            <span className="font-mono font-bold">{c.v.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={c.min}
            max={c.max}
            step={0.05}
            value={c.v}
            onChange={(e) => c.set(parseFloat(e.target.value))}
            className="w-full"
            aria-label={c.label}
          />
        </div>
      ))}
      <div className="space-y-2 pt-2 border-t border-[var(--border-subtle)]">
        <VectorBars label="Forget Gate f_t" values={trace.f_t} colorClass="bg-amber-400" />
        <VectorBars label="Input Gate i_t" values={trace.i_t} colorClass="bg-emerald-400" />
        <VectorBars label="Candidate C̃_t" values={trace.C_tilde} colorClass="bg-violet-400" signed />
        <VectorBars label="Cell State C_t" values={trace.C_t} colorClass="bg-cyan-400" signed />
        <VectorBars label="Hidden State h_t" values={trace.h_t} colorClass="bg-blue-400" signed />
      </div>
    </div>
  );
};

export const LiveSimulatorView: React.FC = () => {
  const { animationSpeed, reduceMotion } = useLab();
  const [dimMode, setDimMode] = useState<'1x1' | '2x2' | '3x3'>('2x2');
  const [xVec, setXVec] = useState<Vector>([0.9, -0.4]);
  const [hPrev, setHPrev] = useState<Vector>([0.35, -0.25]);
  const [cPrev, setCPrev] = useState<Vector>([0.8, -0.5]);
  const [weights, setWeights] = useState<LSTMWeights>(() => createPresetLSTM(2, 2).weights);

  const [stage, setStage] = useState<number>(12);
  const [playing, setPlaying] = useState(false);

  const applyPreset = (mode: '1x1' | '2x2' | '3x3') => {
    setDimMode(mode);
    const dim = mode === '1x1' ? 1 : mode === '2x2' ? 2 : 3;
    const p = createPresetLSTM(dim, dim);
    setXVec(p.x_t);
    setHPrev(p.h_prev);
    setCPrev(p.C_prev);
    setWeights(p.weights);
  };

  useEffect(() => {
    if (!playing) return;
    const ms = animationSpeed === 'slow' ? 1300 : animationSpeed === 'fast' ? 450 : 800;
    const timer = window.setInterval(() => {
      setStage((s) => (s >= 12 ? 1 : s + 1));
    }, ms);
    return () => window.clearInterval(timer);
  }, [playing, animationSpeed]);

  const { trace, error } = useMemo(() => {
    try {
      return {
        trace: lstmStep({ x_t: xVec, h_prev: hPrev, C_prev: cPrev, weights }),
        error: null as string | null,
      };
    } catch (e) {
      return { trace: null, error: e instanceof Error ? e.message : 'Invalid inputs' };
    }
  }, [xVec, hPrev, cPrev, weights]);

  const updateGateBias = (gate: 'forget' | 'input' | 'candidate' | 'output', idx: number, val: number) => {
    setWeights((prev) => {
      const next = structuredClone(prev);
      next[gate].b[idx] = val;
      return next;
    });
  };

  const updateGateWeight = (
    gate: 'forget' | 'input' | 'candidate' | 'output',
    r: number,
    c: number,
    val: number
  ) => {
    setWeights((prev) => {
      const next = structuredClone(prev);
      next[gate].W[r][c] = val;
      return next;
    });
  };

  const stageMeta = ANIMATION_STAGES[stage - 1];

  return (
    <div className="space-y-6">
      {/* Header + Presets */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Lab 1 & Lab 2: Live LSTM Cell Simulator & Synchronized Flow</h1>
          <p className="text-xs sm:text-sm text-[var(--text-secondary)]">
            Every formula, animation stage, particle highlight, and memory bar is computed live from your exact matrices and vectors.
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5" role="group" aria-label="Vector Dimension Presets">
          {(['1x1', '2x2', '3x3'] as const).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => applyPreset(m)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold ${
                dimMode === m
                  ? 'bg-[var(--accent-blue)] text-white'
                  : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
              }`}
            >
              Preset {m} (H={m[0]}, D={m[2]})
            </button>
          ))}
        </div>
      </div>

      {/* Synchronized 12-Stage Animation Control Strip */}
      <section className="lab-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-xs font-bold uppercase text-[var(--accent-cyan)]">{stageMeta.title}</div>
            <p className="text-xs text-[var(--text-secondary)] m-0">{stageMeta.desc}</p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                setStage((s) => Math.max(1, s - 1));
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
            >
              <StepBack className="w-3.5 h-3.5" /> Prev
            </button>
            <button
              type="button"
              onClick={() => {
                if (stage >= 12) setStage(1);
                setPlaying(!playing);
              }}
              className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[var(--accent-blue)] text-white font-semibold"
            >
              {playing ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{playing ? 'Pause' : 'Auto-Run'}</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                setStage((s) => Math.min(12, s + 1));
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
            >
              Next <StepForward className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => {
                setPlaying(false);
                setStage(12);
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
            >
              <RotateCcw className="w-3.5 h-3.5" /> All 12
            </button>
          </div>
        </div>

        {/* Timeline Slider */}
        <div className="flex items-center gap-3">
          <label htmlFor="stage-timeline" className="text-xs font-mono shrink-0">
            Timeline:
          </label>
          <input
            id="stage-timeline"
            type="range"
            min={1}
            max={12}
            value={stage}
            onChange={(e) => {
              setPlaying(false);
              setStage(parseInt(e.target.value, 10));
            }}
            className="flex-1"
          />
          <span className="text-xs font-mono w-12 text-right">{stage}/12</span>
        </div>

        {/* Synchronized Live Dataflow Diagram */}
        {trace && (
          <div className="overflow-x-auto rounded-xl border border-[var(--border-subtle)] bg-[#060b18] p-3">
            <svg viewBox="0 0 880 260" className="w-full min-w-[680px] h-auto" role="img" aria-label="Synchronized LSTM signal flow">
              {/* Memory Conveyor */}
              <line
                x1="80"
                y1="52"
                x2="790"
                y2="52"
                stroke="#22d3ee"
                strokeWidth={Math.max(2, Math.min(7, Math.abs(trace.C_t[0]) * 3 + 2))}
                opacity={stage >= 3 ? 0.9 : 0.2}
              />
              {/* Stage-driven particle */}
              {!reduceMotion && playing && (
                <circle r="5" fill="#22d3ee" className="motion-animated">
                  <animate attributeName="cx" values="90;280;500;780" dur="1.2s" repeatCount="indefinite" />
                  <animate attributeName="cy" values="52;52;52;52" dur="1.2s" repeatCount="indefinite" />
                </circle>
              )}

              {/* Nodes reflecting real values */}
              {[
                { x: 15, y: 30, w: 95, h: 44, label: 'C_(t-1)', val: trace.C_prev[0], minStage: 3, col: '#22d3ee' },
                { x: 15, y: 190, w: 95, h: 44, label: 'h_(t-1)', val: trace.h_prev[0], minStage: 2, col: '#60a5fa' },
                { x: 135, y: 190, w: 85, h: 44, label: 'x_t', val: trace.x_t[0], minStage: 1, col: '#34d399' },
                { x: 245, y: 115, w: 110, h: 52, label: 'Forget f_t', val: trace.f_t[0], minStage: 4, col: '#f59e0b' },
                { x: 375, y: 115, w: 110, h: 52, label: 'Input i_t', val: trace.i_t[0], minStage: 5, col: '#10b981' },
                { x: 505, y: 115, w: 110, h: 52, label: 'Cand C̃_t', val: trace.C_tilde[0], minStage: 6, col: '#a78bfa' },
                { x: 375, y: 26, w: 120, h: 50, label: 'Retained f·C', val: trace.retainedMemory[0], minStage: 7, col: '#fbbf24' },
                { x: 515, y: 26, w: 115, h: 50, label: 'Added i·C̃', val: trace.addedMemory[0], minStage: 8, col: '#34d399' },
                { x: 645, y: 115, w: 110, h: 52, label: 'Output o_t', val: trace.o_t[0], minStage: 10, col: '#38bdf8' },
                { x: 765, y: 26, w: 100, h: 50, label: 'C_t', val: trace.C_t[0], minStage: 9, col: '#22d3ee' },
                { x: 765, y: 190, w: 100, h: 44, label: 'h_t', val: trace.h_t[0], minStage: 11, col: '#60a5fa' },
              ].map((b) => {
                const active = stage >= b.minStage;
                return (
                  <g key={b.label} opacity={active ? 1 : 0.25}>
                    <rect
                      x={b.x}
                      y={b.y}
                      width={b.w}
                      height={b.h}
                      rx="8"
                      fill="#0f172a"
                      stroke={stage === b.minStage ? '#ffffff' : b.col}
                      strokeWidth={stage === b.minStage ? 3 : 1.8}
                    />
                    <text x={b.x + b.w / 2} y={b.y + 19} textAnchor="middle" fill="#e2e8f0" fontSize="11" fontWeight="700">
                      {b.label}
                    </text>
                    <text x={b.x + b.w / 2} y={b.y + 36} textAnchor="middle" fill={b.col} fontSize="11" fontFamily="monospace">
                      d0={b.val.toFixed(3)}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        )}
      </section>

      {error && (
        <div role="alert" className="p-3 rounded-lg bg-rose-500/15 border border-rose-500 text-rose-300 text-xs">
          Dimension / Input Validation Error: {error}
        </div>
      )}

      {/* Inputs + Gate Parameter Controls vs Live Numerical Trace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Left: Input & Weight Editors */}
        <div className="xl:col-span-5 lab-card p-4 space-y-4 text-xs">
          <h2 className="text-base font-bold">Inputs & Learnable Gate Parameters</h2>

          <div className="grid grid-cols-1 gap-3">
            {[
              { title: 'Current Input x_t', vec: xVec, setter: setXVec },
              { title: 'Previous Hidden h_(t-1)', vec: hPrev, setter: setHPrev },
              { title: 'Previous Cell C_(t-1)', vec: cPrev, setter: setCPrev },
            ].map((item) => (
              <div key={item.title} className="lab-elevated p-3 space-y-2">
                <div className="font-semibold">{item.title}</div>
                <div className="grid grid-cols-3 gap-2">
                  {item.vec.map((val, i) => (
                    <div key={i}>
                      <label className="text-[10px] text-[var(--text-muted)] block">dim {i}</label>
                      <input
                        type="number"
                        step={0.1}
                        value={val}
                        onChange={(e) => {
                          const next = [...item.vec];
                          next[i] = parseFloat(e.target.value) || 0;
                          item.setter(next);
                        }}
                        className="w-full px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] font-mono"
                      />
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>

          {/* Gate Weights & Biases */}
          {(['forget', 'input', 'candidate', 'output'] as const).map((gName) => {
            const g = weights[gName];
            return (
              <div key={gName} className="lab-elevated p-3 space-y-2">
                <div className="font-bold capitalize text-[var(--accent-cyan)]">{gName} Gate Weights & Bias</div>
                <div className="space-y-1.5">
                  {g.W.map((row, r) => (
                    <div key={r} className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[10px] text-[var(--text-muted)] w-10">W[{r}]:</span>
                      {row.map((wVal, c) => (
                        <input
                          key={c}
                          type="number"
                          step={0.1}
                          value={wVal}
                          onChange={(e) => updateGateWeight(gName, r, c, parseFloat(e.target.value) || 0)}
                          aria-label={`${gName} weight row ${r} col ${c}`}
                          className="w-14 px-1.5 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-surface)] font-mono text-[11px]"
                        />
                      ))}
                      <span className="text-[10px] text-[var(--text-muted)] ml-1">b[{r}]:</span>
                      <input
                        type="number"
                        step={0.1}
                        value={g.b[r]}
                        onChange={(e) => updateGateBias(gName, r, parseFloat(e.target.value) || 0)}
                        aria-label={`${gName} bias ${r}`}
                        className="w-14 px-1.5 py-1 rounded border border-[var(--accent-blue)]/50 bg-[var(--bg-surface)] font-mono text-[11px]"
                      />
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>

        {/* Right: All 12 Required Outputs + Colored Memory Bars + Equation Trace */}
        {trace && (
          <div className="xl:col-span-7 lab-card p-4 space-y-3">
            <h2 className="text-base font-bold">Live Numerical Trace & Dynamic Memory Bars (All 12 Outputs)</h2>

            <div className="p-3 rounded-lg bg-[var(--bg-canvas)] border border-[var(--border-subtle)]">
              <KaTeXBlock
                latex={`C_t = f_t \\odot C_{t-1} + i_t \\odot \\tilde{C}_t = [${trace.retainedMemory.map((v) => v.toFixed(3)).join(', ')}] + [${trace.addedMemory.map((v) => v.toFixed(3)).join(', ')}] = [${trace.C_t.map((v) => v.toFixed(3)).join(', ')}]`}
                displayMode
              />
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
              <VectorBars label="1. Concatenated z_t = [h_(t-1); x_t]" values={trace.z_t} colorClass="bg-slate-400" signed />
              <VectorBars label="2. Forget Pre-activation a_f" values={trace.a_f} colorClass="bg-amber-600" signed />
              <VectorBars label="3. Forget Gate f_t = σ(a_f)" values={trace.f_t} colorClass="bg-amber-400" />
              <VectorBars label="4. Input Pre-activation a_i" values={trace.a_i} colorClass="bg-emerald-600" signed />
              <VectorBars label="5. Input Gate i_t = σ(a_i)" values={trace.i_t} colorClass="bg-emerald-400" />
              <VectorBars label="6. Candidate Pre-activation a_C" values={trace.a_C} colorClass="bg-violet-600" signed />
              <VectorBars label="7. Candidate Memory C̃_t = tanh(a_C)" values={trace.C_tilde} colorClass="bg-violet-400" signed />
              <VectorBars label="8. Retained Memory f_t ⊙ C_(t-1)" values={trace.retainedMemory} colorClass="bg-amber-300" signed />
              <VectorBars label="9. Added New Memory i_t ⊙ C̃_t" values={trace.addedMemory} colorClass="bg-emerald-300" signed />
              <VectorBars label="10. Updated Cell State C_t" values={trace.C_t} colorClass="bg-cyan-400" signed />
              <VectorBars label="11. Output Gate o_t = σ(W_o z_t + b_o)" values={trace.o_t} colorClass="bg-sky-400" />
              <VectorBars label="12. New Hidden State h_t = o_t ⊙ tanh(C_t)" values={trace.h_t} colorClass="bg-blue-500" signed />
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
