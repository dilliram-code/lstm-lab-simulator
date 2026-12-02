import React, { useEffect, useMemo, useState } from 'react';
import { Pause, Play, RotateCcw, StepForward } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  createPresetLSTM,
  createPresetReadout,
  lstmBPTT,
  lstmForwardSequence,
} from '../../math/lstmEngine';
import { KaTeXBlock } from '../common/KaTeXBlock';

// ============================================================================
// PART 7: FORWARD PROPAGATION LABORATORY (5-Step Sequence x1..x5)
// ============================================================================
export const ForwardPropagationView: React.FC = () => {
  const [seqInputs, setSeqInputs] = useState<number[]>([0.8, 0.3, -0.5, 0.9, 0.2]);
  const [executedSteps, setExecutedSteps] = useState<number>(5);
  const [selectedStep, setSelectedStep] = useState<number>(0);
  const [running, setRunning] = useState(false);

  const preset = useMemo(() => createPresetLSTM(1, 1), []);
  const traces = useMemo(
    () =>
      lstmForwardSequence(
        seqInputs.map((v) => [v]),
        preset.weights,
        [0.4],
        [0.6]
      ),
    [seqInputs, preset]
  );

  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => {
      setExecutedSteps((prev) => {
        if (prev >= 5) {
          setRunning(false);
          return 5;
        }
        return prev + 1;
      });
    }, 750);
    return () => window.clearInterval(id);
  }, [running]);

  const chartData = traces.slice(0, executedSteps).map((tr, idx) => ({
    step: `t=${idx + 1}`,
    x: tr.x_t[0],
    f: Number(tr.f_t[0].toFixed(4)),
    i: Number(tr.i_t[0].toFixed(4)),
    C: Number(tr.C_t[0].toFixed(4)),
    h: Number(tr.h_t[0].toFixed(4)),
  }));

  const inspected = traces[Math.min(selectedStep, Math.max(0, executedSteps - 1))];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Forward Propagation Laboratory</h1>
          <p className="text-sm text-[var(--text-secondary)]">
            Step through a 5-time-step sequence <code>x₁..x₅</code> and inspect how each step uses the previous step’s{' '}
            <code>(h_(t-1), C_(t-1))</code>.
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5 text-xs">
          <button
            type="button"
            onClick={() => setExecutedSteps((s) => Math.min(5, s + 1))}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
          >
            <StepForward className="w-3.5 h-3.5" /> Execute 1 Step
          </button>
          <button
            type="button"
            onClick={() => {
              if (executedSteps >= 5) setExecutedSteps(1);
              setRunning(!running);
            }}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[var(--accent-blue)] text-white font-semibold"
          >
            {running ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {running ? 'Pause' : 'Execute All'}
          </button>
          <button
            type="button"
            onClick={() => {
              setRunning(false);
              setExecutedSteps(1);
              setSelectedStep(0);
            }}
            className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
          >
            <RotateCcw className="w-3.5 h-3.5" /> Reset
          </button>
        </div>
      </div>

      {/* Editable x1..x5 Sequence */}
      <div className="lab-card p-4 space-y-3">
        <div className="text-xs font-bold uppercase text-[var(--accent-cyan)]">Sample Sequence x₁ .. x₅</div>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
          {seqInputs.map((v, i) => (
            <div key={i}>
              <label htmlFor={`fp-x-${i}`} className="block text-xs font-mono mb-1">
                x_{i + 1}
              </label>
              <input
                id={`fp-x-${i}`}
                type="number"
                step={0.1}
                value={v}
                onChange={(e) => {
                  const next = [...seqInputs];
                  next[i] = parseFloat(e.target.value) || 0;
                  setSeqInputs(next);
                }}
                className="w-full px-2.5 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono text-xs"
              />
            </div>
          ))}
        </div>
      </div>

      {/* Step Comparison Table */}
      <div className="lab-card p-4 overflow-x-auto">
        <table className="w-full text-xs text-left border-collapse">
          <thead>
            <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
              <th scope="col" className="py-2 pr-3">Step</th>
              <th scope="col" className="py-2 pr-3">x_t</th>
              <th scope="col" className="py-2 pr-3">h_(t-1)</th>
              <th scope="col" className="py-2 pr-3">C_(t-1)</th>
              <th scope="col" className="py-2 pr-3">f_t</th>
              <th scope="col" className="py-2 pr-3">i_t</th>
              <th scope="col" className="py-2 pr-3">C̃_t</th>
              <th scope="col" className="py-2 pr-3">C_t</th>
              <th scope="col" className="py-2 pr-3">o_t</th>
              <th scope="col" className="py-2">h_t</th>
            </tr>
          </thead>
          <tbody className="font-mono">
            {traces.map((tr, idx) => {
              const active = idx < executedSteps;
              return (
                <tr
                  key={idx}
                  onClick={() => active && setSelectedStep(idx)}
                  className={`border-b border-[var(--border-subtle)]/40 cursor-pointer ${
                    selectedStep === idx ? 'bg-[var(--bg-elevated)]' : ''
                  } ${active ? '' : 'opacity-30'}`}
                >
                  <th scope="row" className="py-2 pr-3 font-sans text-[var(--accent-cyan)]">t={idx + 1}</th>
                  <td className="py-2 pr-3">{tr.x_t[0].toFixed(2)}</td>
                  <td className="py-2 pr-3">{active ? tr.h_prev[0].toFixed(4) : '—'}</td>
                  <td className="py-2 pr-3">{active ? tr.C_prev[0].toFixed(4) : '—'}</td>
                  <td className="py-2 pr-3 tone-amber">{active ? tr.f_t[0].toFixed(4) : '—'}</td>
                  <td className="py-2 pr-3 tone-emerald">{active ? tr.i_t[0].toFixed(4) : '—'}</td>
                  <td className="py-2 pr-3 tone-violet">{active ? tr.C_tilde[0].toFixed(4) : '—'}</td>
                  <td className="py-2 pr-3 tone-cyan font-bold">{active ? tr.C_t[0].toFixed(4) : '—'}</td>
                  <td className="py-2 pr-3 tone-sky">{active ? tr.o_t[0].toFixed(4) : '—'}</td>
                  <td className="py-2 tone-blue font-bold">{active ? tr.h_t[0].toFixed(4) : '—'}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Trajectory Chart + Selected Step Numerical Breakdown */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="lab-card p-4">
          <div className="text-xs font-bold mb-2">State & Gate Trajectory Across Time Steps</div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                <XAxis dataKey="step" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-strong)', color: 'var(--text-primary)', fontSize: 12 }} />
                <Line type="monotone" dataKey="C" name="Cell State C_t" stroke="#22d3ee" strokeWidth={2.5} />
                <Line type="monotone" dataKey="h" name="Hidden State h_t" stroke="#60a5fa" strokeWidth={2.5} />
                <Line type="monotone" dataKey="f" name="Forget Gate f_t" stroke="#fbbf24" strokeWidth={1.8} />
                <Line type="monotone" dataKey="i" name="Input Gate i_t" stroke="#34d399" strokeWidth={1.8} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lab-card p-4 space-y-2 text-xs font-mono">
          <div className="font-sans text-sm font-bold">
            Inspected Step t={Math.min(selectedStep, executedSteps - 1) + 1} Worked Calculation
          </div>
          <div>z_t = [h_(t-1), x_t] = [{inspected.z_t.map((v) => v.toFixed(4)).join(', ')}]</div>
          <div className="tone-amber">
            f_t = σ({inspected.a_f[0].toFixed(4)}) = {inspected.f_t[0].toFixed(4)}
          </div>
          <div className="tone-emerald">
            i_t = σ({inspected.a_i[0].toFixed(4)}) = {inspected.i_t[0].toFixed(4)}
          </div>
          <div className="tone-violet">
            C̃_t = tanh({inspected.a_C[0].toFixed(4)}) = {inspected.C_tilde[0].toFixed(4)}
          </div>
          <div className="tone-cyan font-bold">
            C_t = {inspected.retainedMemory[0].toFixed(4)} + {inspected.addedMemory[0].toFixed(4)} = {inspected.C_t[0].toFixed(4)}
          </div>
          <div className="tone-blue font-bold">
            h_t = {inspected.o_t[0].toFixed(4)} × tanh({inspected.C_t[0].toFixed(4)}) = {inspected.h_t[0].toFixed(4)}
          </div>
        </div>
      </div>
    </div>
  );
};

// ============================================================================
// PART 8: BACKPROPAGATION THROUGH TIME (BPTT) LABORATORY
// ============================================================================
export const BPTTLabView: React.FC = () => {
  const [clipNorm, setClipNorm] = useState(5.0);
  const [lr, setLr] = useState(0.05);
  const [forgetBias, setForgetBias] = useState(1.2);
  const [selectedT, setSelectedT] = useState(4); // 0..4

  const bptt = useMemo(() => {
    const p = createPresetLSTM(1, 1);
    p.weights.forget.b = [forgetBias];
    const readout = createPresetReadout(1, 1);
    const seq = [[0.8], [0.2], [-0.4], [0.9], [0.5]];
    const targets = [[0.4], [0.25], [-0.1], [0.6], [0.55]];
    return lstmBPTT(seq, targets, p.weights, readout, {
      learningRate: lr,
      clipNorm,
      initialH: [0.4],
      initialC: [0.6],
    });
  }, [clipNorm, lr, forgetBias]);

  const stepDetail = bptt.steps[selectedT] || bptt.steps[bptt.steps.length - 1];

  const decayChartData = bptt.steps.map((s) => ({
    step: `t=${s.t}`,
    lstmCarry: Number(s.cellCarryNorm.toFixed(4)),
    vanillaRnnApprox: Number(Math.pow(0.42, 5 - s.t).toFixed(4)),
    dL_dC: Number(Math.abs(s.dL_dC_t[0]).toFixed(4)),
  }));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Backpropagation Through Time (BPTT) Laboratory</h1>
        <p className="text-sm text-[var(--text-secondary)]">
          Exact reverse-mode gradient propagation from t=5 back to t=1. Forward pass flows left-to-right;
          exact analytical gradients flow right-to-left.
        </p>
      </div>

      {/* Controls */}
      <div className="lab-card p-4 grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
        <div>
          <div className="flex justify-between mb-1">
            <span className="font-semibold">Forget Gate Bias b_f (Controls Cell Highway)</span>
            <span className="font-mono font-bold">{forgetBias.toFixed(2)}</span>
          </div>
          <input type="range" min={-2.5} max={3.0} step={0.1} value={forgetBias} onChange={(e) => setForgetBias(parseFloat(e.target.value))} className="w-full" />
        </div>
        <div>
          <div className="flex justify-between mb-1">
            <span className="font-semibold">Gradient Clip Threshold τ</span>
            <span className="font-mono font-bold">{clipNorm.toFixed(2)}</span>
          </div>
          <input type="range" min={0.05} max={5.0} step={0.05} value={clipNorm} onChange={(e) => setClipNorm(parseFloat(e.target.value))} className="w-full" />
        </div>
        <div>
          <div className="flex justify-between mb-1">
            <span className="font-semibold">Learning Rate η</span>
            <span className="font-mono font-bold">{lr.toFixed(3)}</span>
          </div>
          <input type="range" min={0.005} max={0.3} step={0.005} value={lr} onChange={(e) => setLr(parseFloat(e.target.value))} className="w-full" />
        </div>
      </div>

      {/* Unrolled Bi-Directional Flow Selector */}
      <div className="lab-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-bold tone-emerald">Forward Propagation (t=1 → t=5)</span>
          <span className="font-mono">Total MSE Loss = {bptt.totalLoss.toFixed(5)}</span>
          <span className="font-bold tone-rose">← Backward Gradients (t=5 → t=1)</span>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-5 gap-2.5">
          {bptt.steps.map((st, idx) => (
            <button
              key={st.t}
              type="button"
              onClick={() => setSelectedT(idx)}
              className={`p-3 rounded-xl border text-left text-xs transition-all ${
                selectedT === idx
                  ? 'border-rose-400 bg-[var(--bg-elevated)] shadow-md'
                  : 'border-[var(--border-subtle)] bg-[var(--bg-surface)]'
              }`}
            >
              <div className="font-bold tone-cyan">Step t={st.t}</div>
              <div className="font-mono text-[11px] mt-1">ŷ={st.y_hat[0].toFixed(3)} / y={st.y_target[0].toFixed(2)}</div>
              <div className="font-mono text-[11px] tone-amber">loss_t={st.loss_t.toFixed(4)}</div>
              <div className="font-mono text-[11px] tone-rose mt-1">∂L/∂C_t={st.dL_dC_t[0].toFixed(4)}</div>
              <div className="font-mono text-[11px] tone-violet">∂L/∂h_t={st.dL_dh_t[0].toFixed(4)}</div>
            </button>
          ))}
        </div>
      </div>

      {/* Selected Step Gradient Breakdown + Decay Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="lab-card p-5 space-y-3 text-xs">
          <h2 className="text-base font-bold">Time Step t={stepDetail.t} Analytical Gradient Inspector</h2>
          <div className="p-2.5 rounded-lg bg-[var(--bg-canvas)] border border-[var(--border-subtle)]">
            <KaTeXBlock latex="\frac{\partial \mathcal{L}}{\partial C_t} = \frac{\partial \mathcal{L}}{\partial h_t} \odot o_t \odot (1 - \tanh^2(C_t)) + \frac{\partial \mathcal{L}}{\partial C_{t+1}} \odot f_{t+1}" displayMode />
          </div>
          <div className="grid grid-cols-2 gap-2 font-mono">
            <div className="lab-elevated p-2.5">Loss L_t = {stepDetail.loss_t.toFixed(5)}</div>
            <div className="lab-elevated p-2.5">∂L/∂ŷ_t = {stepDetail.dL_dy_hat[0].toFixed(5)}</div>
            <div className="lab-elevated p-2.5 tone-rose">∂L/∂h_t = {stepDetail.dL_dh_t[0].toFixed(5)}</div>
            <div className="lab-elevated p-2.5 tone-cyan">∂L/∂C_t = {stepDetail.dL_dC_t[0].toFixed(5)}</div>
            <div className="lab-elevated p-2.5">∂L/∂f_t = {stepDetail.dL_df_t[0].toFixed(5)}</div>
            <div className="lab-elevated p-2.5">∂L/∂i_t = {stepDetail.dL_di_t[0].toFixed(5)}</div>
            <div className="lab-elevated p-2.5">∂L/∂C̃_t = {stepDetail.dL_dC_tilde[0].toFixed(5)}</div>
            <div className="lab-elevated p-2.5">∂L/∂o_t = {stepDetail.dL_do_t[0].toFixed(5)}</div>
          </div>

          <div className="p-3 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] space-y-1 font-mono">
            <div>
              Global Gradient Norm: <strong>{bptt.gradNormBeforeClip.toFixed(5)}</strong> → After Clip:{' '}
              <strong className={bptt.clipped ? 'tone-amber' : 'tone-emerald'}>
                {bptt.gradNormAfterClip.toFixed(5)} {bptt.clipped ? '(CLIPPED)' : '(Unclipped)'}
              </strong>
            </div>
            <div>Accumulated dW_f = [{bptt.grads.dW_f[0].map((v) => v.toFixed(5)).join(', ')}]</div>
            <div>Updated b_f preview = {bptt.updatedWeightsPreview.weights.forget.b[0].toFixed(5)}</div>
          </div>
        </div>

        <div className="lab-card p-5 space-y-3">
          <h2 className="text-base font-bold">Cell-State Gradient Highway vs Simple RNN Vanishing</h2>
          <p className="text-xs text-[var(--text-secondary)]">
            Adjust <strong>b_f</strong> above: high forget bias keeps the cumulative cell carry near 1.0 back to t=1, whereas
            vanilla RNN Jacobians shrink exponentially backward.
          </p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={decayChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                <XAxis dataKey="step" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-strong)', color: 'var(--text-primary)', fontSize: 12 }} />
                <Bar dataKey="lstmCarry" name="LSTM Carry Π f_t" fill="#22d3ee" />
                <Bar dataKey="vanillaRnnApprox" name="Vanilla RNN Decay" fill="#fb7185" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
};
