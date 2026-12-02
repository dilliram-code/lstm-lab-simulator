import React, { useMemo, useState } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  dot,
  hadamard,
  matMul,
  Matrix,
  relu,
  reluDerivative,
  sigmoid,
  sigmoidDerivative,
  tanhAct,
  tanhDerivative,
  vecAdd,
  Vector,
} from '../../math/lstmEngine';
import { KaTeXBlock } from '../common/KaTeXBlock';

function parseMatrixText(txt: string): Matrix {
  const rows = txt
    .trim()
    .split('\n')
    .map((line) =>
      line
        .split(/[\s,]+/)
        .filter(Boolean)
        .map((n) => {
          const val = Number(n);
          if (!Number.isFinite(val)) throw new Error(`Invalid number "${n}"`);
          return val;
        })
    )
    .filter((r) => r.length > 0);
  if (rows.length === 0) throw new Error('Matrix cannot be empty.');
  const cols = rows[0].length;
  for (let i = 1; i < rows.length; i++) {
    if (rows[i].length !== cols) {
      throw new Error(`Row ${i + 1} has ${rows[i].length} cols, expected ${cols}.`);
    }
  }
  return rows;
}

function parseVectorText(txt: string): Vector {
  const vals = txt
    .trim()
    .split(/[\s,]+/)
    .filter(Boolean)
    .map((n) => {
      const val = Number(n);
      if (!Number.isFinite(val)) throw new Error(`Invalid number "${n}"`);
      return val;
    });
  if (vals.length === 0) throw new Error('Vector cannot be empty.');
  return vals;
}

export const MathPlaygroundView: React.FC = () => {
  const [tab, setTab] = useState<'scalar' | 'explorer' | 'matrix' | 'derivations'>('scalar');

  // Scalar step-by-step calculator
  const [zInput, setZInput] = useState(0.5);
  const [scalarFn, setScalarFn] = useState<'sigmoid' | 'tanh' | 'relu'>('sigmoid');

  // Interactive Matrix & Vector Calculator
  const [matAText, setMatAText] = useState('0.5, 0.7\n0.6, 0.9');
  const [matBText, setMatBText] = useState('0.4, 0.1\n0.8, -0.3');
  const [vecUText, setVecUText] = useState('0.4, 0.8');
  const [vecVText, setVecVText] = useState('0.5, 0.7');
  const [matrixOp, setMatrixOp] = useState<'matmul' | 'dot' | 'vecAdd' | 'hadamard' | 'sigA' | 'tanhA'>('matmul');

  const curvePoints = useMemo(() => {
    const arr = [];
    for (let x = -5; x <= 5; x += 0.25) {
      arr.push({
        z: x,
        sigmoid: Number(sigmoid(x).toFixed(4)),
        sigmoidPrime: Number(sigmoidDerivative(x).toFixed(4)),
        tanh: Number(tanhAct(x).toFixed(4)),
        tanhPrime: Number(tanhDerivative(x).toFixed(4)),
        relu: Number(relu(x).toFixed(4)),
        reluPrime: Number(reluDerivative(x).toFixed(4)),
      });
    }
    return arr;
  }, []);

  const matrixResult = useMemo(() => {
    try {
      if (matrixOp === 'matmul') {
        const A = parseMatrixText(matAText);
        const B = parseMatrixText(matBText);
        return { kind: 'matrix' as const, value: matMul(A, B), dims: `${A.length}×${A[0].length} · ${B.length}×${B[0].length}`, error: null };
      }
      if (matrixOp === 'sigA' || matrixOp === 'tanhA') {
        const A = parseMatrixText(matAText);
        const fn = matrixOp === 'sigA' ? sigmoid : tanhAct;
        return {
          kind: 'matrix' as const,
          value: A.map((r) => r.map(fn)),
          dims: `${A.length}×${A[0].length} element-wise`,
          error: null,
        };
      }
      const u = parseVectorText(vecUText);
      const v = parseVectorText(vecVText);
      if (matrixOp === 'dot') {
        return { kind: 'scalar' as const, value: dot(u, v), dims: `(${u.length}) · (${v.length})`, error: null };
      }
      if (matrixOp === 'vecAdd') {
        return { kind: 'vector' as const, value: vecAdd(u, v), dims: `(${u.length}) + (${v.length})`, error: null };
      }
      return { kind: 'vector' as const, value: hadamard(u, v), dims: `(${u.length}) ⊙ (${v.length})`, error: null };
    } catch (e) {
      return { kind: 'error' as const, error: e instanceof Error ? e.message : 'Invalid operation' };
    }
  }, [matAText, matBText, vecUText, vecVText, matrixOp]);

  const expNegZ = Math.exp(-zInput);
  const expPosZ = Math.exp(zInput);
  const scalarOut =
    scalarFn === 'sigmoid' ? sigmoid(zInput) : scalarFn === 'tanh' ? tanhAct(zInput) : relu(zInput);
  const scalarDeriv =
    scalarFn === 'sigmoid'
      ? sigmoidDerivative(zInput)
      : scalarFn === 'tanh'
        ? tanhDerivative(zInput)
        : reluDerivative(zInput);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Lab 3: Mathematical Playground</h1>
        <p className="text-sm text-[var(--text-secondary)]">
          Inspect exact substitutions, derivatives, side-by-side activation curves, matrix dimensions, and LSTM gradient derivations.
        </p>
      </div>

      <div className="flex flex-wrap gap-1.5" role="tablist">
        {[
          { id: 'scalar' as const, label: 'Step-by-Step Calculator' },
          { id: 'explorer' as const, label: 'Function & Derivative Explorer' },
          { id: 'matrix' as const, label: 'Matrix & Vector Calculator' },
          { id: 'derivations' as const, label: 'Advanced LSTM Derivations' },
        ].map((t) => (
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

      {tab === 'scalar' && (
        <section className="lab-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-base font-bold">Custom Substitution & Intermediate Step Calculator</h2>
            <div className="flex gap-1.5">
              {(['sigmoid', 'tanh', 'relu'] as const).map((fn) => (
                <button
                  key={fn}
                  type="button"
                  onClick={() => setScalarFn(fn)}
                  className={`px-3 py-1 rounded-lg text-xs font-semibold uppercase ${
                    scalarFn === fn
                      ? 'btn-cyan'
                      : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
                  }`}
                >
                  {fn}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label htmlFor="scalar-z-input" className="font-semibold">
              Enter z:
            </label>
            <input
              id="scalar-z-input"
              type="number"
              step={0.1}
              value={zInput}
              onChange={(e) => setZInput(parseFloat(e.target.value) || 0)}
              className="w-28 px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
            />
            <input
              type="range"
              min={-5}
              max={5}
              step={0.1}
              value={Math.max(-5, Math.min(5, zInput))}
              onChange={(e) => setZInput(parseFloat(e.target.value))}
              className="flex-1 min-w-[160px]"
              aria-label="Slide z value"
            />
          </div>

          <div className="lab-elevated p-4 space-y-2 text-xs font-mono">
            <div>1. Entered Value: z = {zInput}</div>
            {scalarFn === 'sigmoid' && (
              <>
                <KaTeXBlock latex={`\\sigma(${zInput}) = \\frac{1}{1 + e^{-(${zInput})}}`} displayMode />
                <div>2. Intermediate: e^(-z) = {expNegZ.toFixed(6)}, denominator = 1 + {expNegZ.toFixed(6)} = {(1 + expNegZ).toFixed(6)}</div>
              </>
            )}
            {scalarFn === 'tanh' && (
              <>
                <KaTeXBlock latex={`\\tanh(${zInput}) = \\frac{e^{${zInput}} - e^{-(${zInput})}}{e^{${zInput}} + e^{-(${zInput})}}`} displayMode />
                <div>2. Intermediate: e^z = {expPosZ.toFixed(6)}, e^-z = {expNegZ.toFixed(6)}</div>
              </>
            )}
            {scalarFn === 'relu' && (
              <>
                <KaTeXBlock latex={`\\text{ReLU}(${zInput}) = \\max(0, ${zInput})`} displayMode />
                <div>2. Intermediate Threshold Check: {zInput} {zInput > 0 ? '> 0 (active)' : '<= 0 (clamped to 0)'}</div>
              </>
            )}
            <div className="text-sm font-bold text-[var(--accent-cyan)]">
              3. Final Output: {scalarOut.toFixed(6)} · Local Derivative: {scalarDeriv.toFixed(6)}
            </div>
          </div>

          <div className="h-56 lab-elevated p-3">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curvePoints}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                <XAxis dataKey="z" type="number" domain={[-5, 5]} stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-strong)', color: 'var(--text-primary)', fontSize: 12 }} />
                <ReferenceLine x={zInput} stroke="#fbbf24" strokeDasharray="4 4" />
                <Line type="monotone" dataKey={scalarFn} stroke="#22d3ee" strokeWidth={2.5} dot={false} />
                <Line type="monotone" dataKey={`${scalarFn}Prime`} name="Derivative" stroke="#fb7185" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {tab === 'explorer' && (
        <section className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {[
            { name: 'Sigmoid σ(z) ∈ (0, 1)', key: 'sigmoid', dKey: 'sigmoidPrime', color: '#22d3ee' },
            { name: 'Tanh(z) ∈ (-1, 1)', key: 'tanh', dKey: 'tanhPrime', color: '#a78bfa' },
            { name: 'ReLU(z) ∈ [0, ∞)', key: 'relu', dKey: 'reluPrime', color: '#34d399' },
          ].map((c) => (
            <div key={c.key} className="lab-card p-4 space-y-2">
              <div className="text-sm font-bold">{c.name}</div>
              <div className="h-52">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={curvePoints}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                    <XAxis dataKey="z" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-strong)', color: 'var(--text-primary)', fontSize: 11 }} />
                    <Line type="monotone" dataKey={c.key} name="f(z)" stroke={c.color} strokeWidth={2.5} dot={false} />
                    <Line type="monotone" dataKey={c.dKey} name="f'(z)" stroke="#fbbf24" strokeWidth={1.8} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          ))}
        </section>
      )}

      {tab === 'matrix' && (
        <section className="lab-card p-5 space-y-4 text-xs">
          <h2 className="text-base font-bold">Matrix & Vector Operations with Dimension Validation</h2>
          <div className="flex flex-wrap gap-1.5">
            {[
              { id: 'matmul' as const, label: 'Matrix Multiply (A × B)' },
              { id: 'dot' as const, label: 'Dot Product (u · v)' },
              { id: 'vecAdd' as const, label: 'Vector Add (u + v)' },
              { id: 'hadamard' as const, label: 'Hadamard (u ⊙ v)' },
              { id: 'sigA' as const, label: 'Element-wise σ(A)' },
              { id: 'tanhA' as const, label: 'Element-wise tanh(A)' },
            ].map((op) => (
              <button
                key={op.id}
                type="button"
                onClick={() => setMatrixOp(op.id)}
                className={`px-3 py-1.5 rounded-lg font-semibold ${
                  matrixOp === op.id
                    ? 'btn-cyan'
                    : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
                }`}
              >
                {op.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {matrixOp === 'matmul' || matrixOp === 'sigA' || matrixOp === 'tanhA' ? (
              <>
                <div>
                  <label htmlFor="mat-a-in" className="block font-semibold mb-1">Matrix A (rows on lines)</label>
                  <textarea
                    id="mat-a-in"
                    rows={3}
                    value={matAText}
                    onChange={(e) => setMatAText(e.target.value)}
                    className="w-full p-2.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
                  />
                </div>
                {matrixOp === 'matmul' && (
                  <div>
                    <label htmlFor="mat-b-in" className="block font-semibold mb-1">Matrix B</label>
                    <textarea
                      id="mat-b-in"
                      rows={3}
                      value={matBText}
                      onChange={(e) => setMatBText(e.target.value)}
                      className="w-full p-2.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
                    />
                  </div>
                )}
              </>
            ) : (
              <>
                <div>
                  <label htmlFor="vec-u-in" className="block font-semibold mb-1">Vector u</label>
                  <input
                    id="vec-u-in"
                    value={vecUText}
                    onChange={(e) => setVecUText(e.target.value)}
                    className="w-full p-2.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
                  />
                </div>
                <div>
                  <label htmlFor="vec-v-in" className="block font-semibold mb-1">Vector v</label>
                  <input
                    id="vec-v-in"
                    value={vecVText}
                    onChange={(e) => setVecVText(e.target.value)}
                    className="w-full p-2.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
                  />
                </div>
              </>
            )}
          </div>

          {matrixResult.error ? (
            <div role="alert" className="p-3 rounded-lg border badge-rose">
              {matrixResult.error}
            </div>
          ) : (
            <div className="lab-elevated p-4 space-y-2 font-mono">
              <div className="text-[var(--text-muted)]">Dimensions: {matrixResult.dims}</div>
              {matrixResult.kind === 'scalar' && (
                <div className="text-lg font-bold text-[var(--accent-cyan)]">{matrixResult.value.toFixed(6)}</div>
              )}
              {matrixResult.kind === 'vector' && (
                <div className="text-sm font-bold text-[var(--accent-cyan)]">
                  [{matrixResult.value.map((x) => x.toFixed(4)).join(', ')}]
                </div>
              )}
              {matrixResult.kind === 'matrix' && (
                <pre className="m-0 text-sm text-[var(--accent-cyan)]">
                  {matrixResult.value.map((r) => `[ ${r.map((x) => x.toFixed(4)).join(', ')} ]`).join('\n')}
                </pre>
              )}
            </div>
          )}
        </section>
      )}

      {tab === 'derivations' && (
        <section className="lab-card p-5 space-y-4 text-xs leading-relaxed">
          <h2 className="text-base font-bold">Advanced Derivation Mode: Why Cell State Preserves Gradients</h2>
          <p className="text-[var(--text-secondary)]">
            Differentiating the cell state update <KaTeXBlock latex="C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t" /> across time gives the direct backward sensitivity:
          </p>
          <div className="p-3 rounded-lg bg-[var(--bg-canvas)] border border-[var(--border-subtle)]">
            <KaTeXBlock
              latex="\frac{\partial \mathcal{L}}{\partial C_{t-1}} = \frac{\partial \mathcal{L}}{\partial C_t} \odot f_t + \text{(indirect gate paths through } h_{t-1}\text{)}"
              displayMode
            />
          </div>
          <p className="text-[var(--text-secondary)]">
            Across an interval from step <KaTeXBlock latex="k" /> to <KaTeXBlock latex="T" />, the direct cell-state highway product is simply:
          </p>
          <div className="p-3 rounded-lg bg-[var(--bg-canvas)] border border-[var(--border-subtle)]">
            <KaTeXBlock
              latex="\prod_{t=k+1}^{T} \operatorname{diag}(f_t)"
              displayMode
            />
          </div>
          <p className="text-[var(--text-secondary)]">
            And for each gate parameter gradient at step <KaTeXBlock latex="t" />:
          </p>
          <div className="p-3 rounded-lg bg-[var(--bg-canvas)] border border-[var(--border-subtle)]">
            <KaTeXBlock
              latex="\frac{\partial \mathcal{L}}{\partial a_{f,t}} = \frac{\partial \mathcal{L}}{\partial C_t} \odot C_{t-1} \odot f_t \odot (1 - f_t), \qquad \frac{\partial \mathcal{L}}{\partial W_f} = \sum_{t=1}^T \frac{\partial \mathcal{L}}{\partial a_{f,t}} z_t^\top"
              displayMode
            />
          </div>
        </section>
      )}
    </div>
  );
};
