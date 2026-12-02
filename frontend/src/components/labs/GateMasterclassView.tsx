import React, { useState } from 'react';
import { hadamard, tanhAct } from '../../math/lstmEngine';
import { KaTeXBlock } from '../common/KaTeXBlock';

type GateTab = 'forget' | 'input' | 'candidate' | 'cell' | 'output' | 'hidden';

export const GateMasterclassView: React.FC = () => {
  const [tab, setTab] = useState<GateTab>('forget');

  // Interactive vector states
  const [cPrev, setCPrev] = useState<[number, number, number]>([1.2, -0.8, 0.5]);
  const [fVec, setFVec] = useState<[number, number, number]>([0.9, 0.25, 0.5]);
  const [iVec, setIVec] = useState<[number, number, number]>([0.2, 0.85, 0.6]);
  const [cTilde, setCTilde] = useState<[number, number, number]>([0.7, 0.8, -0.6]);
  const [oVec, setOVec] = useState<[number, number, number]>([0.9, 0.15, 0.75]);

  const retained = hadamard(fVec, cPrev);
  const added = hadamard(iVec, cTilde);
  const cCurr = retained.map((r, idx) => r + added[idx]);
  const tanhC = cCurr.map(tanhAct);
  const hCurr = hadamard(oVec, tanhC);

  const tabs: Array<{ id: GateTab; label: string }> = [
    { id: 'forget', label: '1. Forget Gate' },
    { id: 'input', label: '2. Input Gate' },
    { id: 'candidate', label: '3. Candidate State' },
    { id: 'cell', label: '4. Cell State (Pathway A+B)' },
    { id: 'output', label: '5. Output Gate' },
    { id: 'hidden', label: '6. Hidden State' },
  ];

  const MemoryCompareRow = ({
    label,
    before,
    gate,
    after,
    accent,
  }: {
    label: string;
    before: number[];
    gate: number[];
    after: number[];
    accent: string;
  }) => (
    <div className="lab-elevated p-4 space-y-3 text-xs">
      <div className="font-bold">{label}</div>
      {[0, 1, 2].map((d) => (
        <div key={d} className="grid grid-cols-1 sm:grid-cols-4 gap-2 items-center font-mono">
          <span>dim {d}</span>
          <div>
            Before: <strong>{before[d].toFixed(3)}</strong>
          </div>
          <div>
            Gate: <strong className={accent}>{gate[d].toFixed(2)}</strong>
          </div>
          <div>
            After: <strong className="text-[var(--accent-cyan)]">{after[d].toFixed(3)}</strong>
          </div>
        </div>
      ))}
    </div>
  );

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Gate-by-Gate Masterclass</h1>
        <p className="text-sm text-[var(--text-secondary)]">
          Deep interactive mastery modules for every gate and state pathway inside an LSTM cell.
        </p>
      </div>

      {/* Tab Bar */}
      <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="LSTM Gate Masterclasses">
        {tabs.map((t) => (
          <button
            key={t.id}
            type="button"
            role="tab"
            aria-selected={tab === t.id}
            onClick={() => setTab(t.id)}
            className={`px-3 py-2 rounded-lg text-xs font-semibold ${
              tab === t.id
                ? 'bg-[var(--accent-blue)] text-white'
                : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
            }`}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* 1. FORGET GATE */}
      {tab === 'forget' && (
        <section className="lab-card p-5 space-y-4">
          <h2 className="text-lg font-bold text-amber-400">Forget Gate Masterclass</h2>
          <KaTeXBlock latex="f_t = \sigma(W_f [h_{t-1}; x_t] + b_f), \quad \text{Retained} = f_t \odot C_{t-1}" displayMode />
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">
            When context changes (e.g., a new subject in a paragraph or a new weather front), old memory dimensions become stale.
            The Forget Gate produces continuous learned values in (0, 1)—never rigid binary switches—scaling each dimension of{' '}
            <code>C_(t-1)</code> proportionally.
          </p>

          <div className="flex flex-wrap gap-2 items-center text-xs">
            <span className="font-semibold">Quick Forget Gate Presets:</span>
            {[0, 0.25, 0.5, 0.75, 1.0].map((v) => (
              <button
                key={v}
                type="button"
                onClick={() => setFVec([v, v, v])}
                className="px-2.5 py-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:border-amber-400 font-mono"
              >
                f = {v}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            {[0, 1, 2].map((d) => (
              <div key={d} className="lab-elevated p-3 space-y-2">
                <div className="flex justify-between font-mono">
                  <span>C_(t-1)[{d}]</span>
                  <span>{cPrev[d].toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-2}
                  max={2}
                  step={0.1}
                  value={cPrev[d]}
                  onChange={(e) => {
                    const n: [number, number, number] = [...cPrev];
                    n[d] = parseFloat(e.target.value);
                    setCPrev(n);
                  }}
                  className="w-full"
                  aria-label={`C prev dim ${d}`}
                />
                <div className="flex justify-between font-mono text-amber-400">
                  <span>f_t[{d}]</span>
                  <span>{fVec[d].toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={fVec[d]}
                  onChange={(e) => {
                    const n: [number, number, number] = [...fVec];
                    n[d] = parseFloat(e.target.value);
                    setFVec(n);
                  }}
                  className="w-full"
                  aria-label={`Forget gate dim ${d}`}
                />
              </div>
            ))}
          </div>

          <MemoryCompareRow
            label="Memory Before vs After Forget Multiplication (f_t ⊙ C_(t-1))"
            before={cPrev}
            gate={fVec}
            after={retained}
            accent="text-amber-400"
          />
        </section>
      )}

      {/* 2. INPUT GATE */}
      {tab === 'input' && (
        <section className="lab-card p-5 space-y-4">
          <h2 className="text-lg font-bold text-emerald-400">Input Gate Masterclass</h2>
          <KaTeXBlock latex="i_t = \sigma(W_i [h_{t-1}; x_t] + b_i), \quad \text{Added} = i_t \odot \tilde{C}_t" displayMode />
          <p className="text-xs text-[var(--text-secondary)]">
            Not every incoming token deserves permanent storage—filler words like "um" or transient sensor spikes should be blocked.
            The Input Gate regulates how much of the Candidate Memory enters the Cell State.
          </p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            {[0, 1, 2].map((d) => (
              <div key={d} className="lab-elevated p-3 space-y-2">
                <div className="flex justify-between font-mono text-emerald-400">
                  <span>Input Gate i_t[{d}]</span>
                  <span>{iVec[d].toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={iVec[d]}
                  onChange={(e) => {
                    const n: [number, number, number] = [...iVec];
                    n[d] = parseFloat(e.target.value);
                    setIVec(n);
                  }}
                  className="w-full"
                />
                <div className="text-[11px] font-mono text-[var(--text-muted)]">
                  Candidate C̃[{d}] = {cTilde[d].toFixed(2)} → Added = {added[d].toFixed(3)}
                </div>
              </div>
            ))}
          </div>
          <MemoryCompareRow
            label="Candidate Admission Filter (i_t ⊙ C̃_t)"
            before={cTilde}
            gate={iVec}
            after={added}
            accent="text-emerald-400"
          />
        </section>
      )}

      {/* 3. CANDIDATE STATE */}
      {tab === 'candidate' && (
        <section className="lab-card p-5 space-y-4">
          <h2 className="text-lg font-bold text-violet-400">Candidate Cell State Masterclass</h2>
          <KaTeXBlock latex="\tilde{C}_t = \tanh(W_C [h_{t-1}; x_t] + b_C) \in (-1, 1)^H" displayMode />
          <p className="text-xs text-[var(--text-secondary)]">
            Candidate memory uses <code>tanh</code> so proposals are strictly bounded in (-1, +1) and zero-centered—enabling both positive additions and negative subtractions to cell memory.
          </p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            {[0, 1, 2].map((d) => (
              <div key={d} className="lab-elevated p-3 space-y-2">
                <div className="flex justify-between font-mono text-violet-400">
                  <span>Candidate C̃_t[{d}]</span>
                  <span>{cTilde[d].toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={-1}
                  max={1}
                  step={0.05}
                  value={cTilde[d]}
                  onChange={(e) => {
                    const n: [number, number, number] = [...cTilde];
                    n[d] = parseFloat(e.target.value);
                    setCTilde(n);
                  }}
                  className="w-full"
                />
                <div className="text-[11px] font-mono">
                  With i_t[{d}]={iVec[d].toFixed(2)} → Contribution = {added[d].toFixed(3)}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* 4. CELL STATE (PATHWAY A + PATHWAY B) */}
      {tab === 'cell' && (
        <section className="lab-card p-5 space-y-4">
          <h2 className="text-lg font-bold text-cyan-400">Cell State Masterclass: Dual Pathway Memory Storage</h2>
          <KaTeXBlock latex="C_t = \underbrace{f_t \odot C_{t-1}}_{\text{Pathway A: Retention}} + \underbrace{i_t \odot \tilde{C}_t}_{\text{Pathway B: New Info}}" displayMode />
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            <div className="p-4 rounded-xl border border-amber-500/40 bg-amber-500/5 space-y-2">
              <div className="font-bold text-amber-400 uppercase">Pathway A: C_(t-1) → Forget Gate → Retained</div>
              <div className="font-mono">C_(t-1) = [{cPrev.map((v) => v.toFixed(2)).join(', ')}]</div>
              <div className="font-mono">f_t = [{fVec.map((v) => v.toFixed(2)).join(', ')}]</div>
              <div className="font-mono font-bold text-amber-300">
                Retained = [{retained.map((v) => v.toFixed(3)).join(', ')}]
              </div>
            </div>
            <div className="p-4 rounded-xl border border-emerald-500/40 bg-emerald-500/5 space-y-2">
              <div className="font-bold text-emerald-400 uppercase">Pathway B: C̃_t → Input Gate → Added</div>
              <div className="font-mono">C̃_t = [{cTilde.map((v) => v.toFixed(2)).join(', ')}]</div>
              <div className="font-mono">i_t = [{iVec.map((v) => v.toFixed(2)).join(', ')}]</div>
              <div className="font-mono font-bold text-emerald-300">
                Added = [{added.map((v) => v.toFixed(3)).join(', ')}]
              </div>
            </div>
          </div>

          <div className="p-4 rounded-xl border border-cyan-500 bg-cyan-500/10 text-center space-y-1">
            <div className="text-xs font-bold uppercase text-cyan-300">Combined Updated Cell State C_t = Pathway A + Pathway B</div>
            <div className="text-lg font-mono font-bold">
              C_t = [{cCurr.map((v) => v.toFixed(4)).join(', ')}]
            </div>
          </div>
          <p className="text-xs text-[var(--text-secondary)]">
            Because Pathway A adds linearly to Pathway B without passing C_(t-1) through tanh or a dense recurrent matrix,
            long-range signals and gradients flow smoothly across dozens of time steps whenever f_t stays near 1.
          </p>
        </section>
      )}

      {/* 5. OUTPUT GATE */}
      {tab === 'output' && (
        <section className="lab-card p-5 space-y-4">
          <h2 className="text-lg font-bold text-sky-400">Output Gate Masterclass</h2>
          <KaTeXBlock latex="o_t = \sigma(W_o [h_{t-1}; x_t] + b_o)" displayMode />
          <p className="text-xs text-[var(--text-secondary)]">
            The Output Gate controls which dimensions of internal memory <code>C_t</code> are exposed through <code>h_t</code> right now.
            Closing <code>o_t → 0</code> hides a memory dimension temporarily without erasing it from <code>C_t</code>!
          </p>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
            {[0, 1, 2].map((d) => (
              <div key={d} className="lab-elevated p-3 space-y-2">
                <div className="flex justify-between font-mono text-sky-400">
                  <span>Output Gate o_t[{d}]</span>
                  <span>{oVec[d].toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={oVec[d]}
                  onChange={(e) => {
                    const n: [number, number, number] = [...oVec];
                    n[d] = parseFloat(e.target.value);
                    setOVec(n);
                  }}
                  className="w-full"
                />
                <div className="font-mono text-[11px]">
                  C_t={cCurr[d].toFixed(3)} (kept safe!) → h_t={hCurr[d].toFixed(3)}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* 6. HIDDEN STATE */}
      {tab === 'hidden' && (
        <section className="lab-card p-5 space-y-4">
          <h2 className="text-lg font-bold text-blue-400">Hidden State Masterclass: Cell State vs Hidden State</h2>
          <KaTeXBlock latex="h_t = o_t \odot \tanh(C_t)" displayMode />
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                  <th scope="col" className="py-2 pr-4">Dimension</th>
                  <th scope="col" className="py-2 pr-4">Updated Cell State C_t (Internal)</th>
                  <th scope="col" className="py-2 pr-4">tanh(C_t)</th>
                  <th scope="col" className="py-2 pr-4">Output Gate o_t</th>
                  <th scope="col" className="py-2">Final Hidden State h_t (External)</th>
                </tr>
              </thead>
              <tbody className="font-mono">
                {[0, 1, 2].map((d) => (
                  <tr key={d} className="border-b border-[var(--border-subtle)]/50">
                    <th scope="row" className="py-2 pr-4 font-sans">dim {d}</th>
                    <td className="py-2 pr-4 text-cyan-400">{cCurr[d].toFixed(4)}</td>
                    <td className="py-2 pr-4 text-violet-400">{tanhC[d].toFixed(4)}</td>
                    <td className="py-2 pr-4 text-sky-400">{oVec[d].toFixed(2)}</td>
                    <td className="py-2 font-bold text-blue-400">{hCurr[d].toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};
