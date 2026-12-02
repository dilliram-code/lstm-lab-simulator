import React, { useMemo, useState } from 'react';
import { ArrowDown, ArrowUp, Check, Copy, Plus, Trash2 } from 'lucide-react';

type LayerKind = 'Input' | 'RNN' | 'LSTM' | 'GRU' | 'Bidirectional' | 'Dropout' | 'Dense' | 'Output';

interface BuilderLayer {
  id: string;
  kind: LayerKind;
  units: number;
  seqLen?: number;
  features?: number;
  returnSequences?: boolean;
  dropoutRate?: number;
}

interface AnalyzedLayer {
  layer: BuilderLayer;
  inputShape: string;
  outputShape: string;
  params: number;
  error?: string;
}

export const NNBuilderView: React.FC = () => {
  const [framework, setFramework] = useState<'pytorch' | 'keras'>('pytorch');
  const [copied, setCopied] = useState(false);

  const [layers, setLayers] = useState<BuilderLayer[]>([
    { id: 'l-1', kind: 'Input', units: 1, seqLen: 12, features: 3 },
    { id: 'l-2', kind: 'LSTM', units: 32, returnSequences: true },
    { id: 'l-3', kind: 'Dropout', units: 0, dropoutRate: 0.2 },
    { id: 'l-4', kind: 'LSTM', units: 16, returnSequences: false },
    { id: 'l-5', kind: 'Dense', units: 8 },
    { id: 'l-6', kind: 'Output', units: 1 },
  ]);

  const addLayer = (kind: LayerKind) => {
    const id = `l-${Date.now()}`;
    const defaults: Record<LayerKind, BuilderLayer> = {
      Input: { id, kind: 'Input', units: 1, seqLen: 12, features: 3 },
      RNN: { id, kind: 'RNN', units: 16, returnSequences: false },
      LSTM: { id, kind: 'LSTM', units: 24, returnSequences: false },
      GRU: { id, kind: 'GRU', units: 24, returnSequences: false },
      Bidirectional: { id, kind: 'Bidirectional', units: 16, returnSequences: false },
      Dropout: { id, kind: 'Dropout', units: 0, dropoutRate: 0.2 },
      Dense: { id, kind: 'Dense', units: 16 },
      Output: { id, kind: 'Output', units: 1 },
    };
    setLayers((prev) => [...prev, defaults[kind]]);
  };

  const moveLayer = (idx: number, dir: -1 | 1) => {
    const target = idx + dir;
    if (target < 0 || target >= layers.length) return;
    setLayers((prev) => {
      const copy = [...prev];
      const [item] = copy.splice(idx, 1);
      copy.splice(target, 0, item);
      return copy;
    });
  };

  const analysis = useMemo(() => {
    const rows: AnalyzedLayer[] = [];
    let is3D = true;
    let seqLen = 12;
    let curDim = 3;

    for (let i = 0; i < layers.length; i++) {
      const l = layers[i];
      const inShape = is3D ? `(B, ${seqLen}, ${curDim})` : `(B, ${curDim})`;

      if (l.kind === 'Input') {
        if (i !== 0) {
          rows.push({
            layer: l,
            inputShape: inShape,
            outputShape: 'Invalid',
            params: 0,
            error: 'Input layer must be the first layer in the architecture.',
          });
          continue;
        }
        seqLen = l.seqLen || 12;
        curDim = l.features || 1;
        is3D = true;
        rows.push({
          layer: l,
          inputShape: `(B, ${seqLen}, ${curDim})`,
          outputShape: `(B, ${seqLen}, ${curDim})`,
          params: 0,
        });
      } else if (l.kind === 'RNN' || l.kind === 'LSTM' || l.kind === 'GRU' || l.kind === 'Bidirectional') {
        if (!is3D) {
          rows.push({
            layer: l,
            inputShape: inShape,
            outputShape: 'Invalid',
            params: 0,
            error: `${l.kind} expects a 3D sequence tensor (B, T, D), but previous layer returned 2D (B, ${curDim}). Enable return_sequences=True on the preceding recurrent layer or move ${l.kind} before Dense.`,
          });
          continue;
        }
        const H = l.units;
        const mult = l.kind === 'LSTM' ? 4 : l.kind === 'GRU' ? 3 : l.kind === 'Bidirectional' ? 8 : 1;
        const biasFactor = framework === 'pytorch' ? 2 : 1;
        const params = mult * H * (H + curDim + biasFactor);
        const outDim = l.kind === 'Bidirectional' ? H * 2 : H;
        is3D = Boolean(l.returnSequences);
        curDim = outDim;
        rows.push({
          layer: l,
          inputShape: inShape,
          outputShape: is3D ? `(B, ${seqLen}, ${outDim})` : `(B, ${outDim})`,
          params,
        });
      } else if (l.kind === 'Dropout') {
        rows.push({
          layer: l,
          inputShape: inShape,
          outputShape: inShape,
          params: 0,
        });
      } else {
        // Dense or Output
        if (is3D && l.kind === 'Output') {
          rows.push({
            layer: l,
            inputShape: inShape,
            outputShape: 'Invalid',
            params: 0,
            error: 'Output Dense layer received 3D sequence (B, T, D). Set the last recurrent layer’s "Return Sequences" to False so it outputs 2D (B, H).',
          });
          continue;
        }
        const params = curDim * l.units + l.units;
        curDim = l.units;
        rows.push({
          layer: l,
          inputShape: inShape,
          outputShape: is3D ? `(B, ${seqLen}, ${curDim})` : `(B, ${curDim})`,
          params,
        });
      }
    }
    return rows;
  }, [layers, framework]);

  const hasError = analysis.some((a) => Boolean(a.error));
  const totalParams = analysis.reduce((acc, a) => acc + a.params, 0);

  const generatedCode = useMemo(() => {
    if (hasError) return '# Fix dimension compatibility errors on the left to generate valid code.';
    const inputLayer = layers[0];
    const T = inputLayer?.seqLen || 12;
    const D = inputLayer?.features || 3;

    if (framework === 'keras') {
      const body = layers
        .map((l, idx) => {
          if (l.kind === 'Input') return `    keras.layers.Input(shape=(${T}, ${D}))`;
          if (l.kind === 'LSTM') return `    keras.layers.LSTM(${l.units}, return_sequences=${l.returnSequences ? 'True' : 'False'})`;
          if (l.kind === 'GRU') return `    keras.layers.GRU(${l.units}, return_sequences=${l.returnSequences ? 'True' : 'False'})`;
          if (l.kind === 'RNN') return `    keras.layers.SimpleRNN(${l.units}, return_sequences=${l.returnSequences ? 'True' : 'False'})`;
          if (l.kind === 'Bidirectional')
            return `    keras.layers.Bidirectional(keras.layers.LSTM(${l.units}, return_sequences=${l.returnSequences ? 'True' : 'False'}))`;
          if (l.kind === 'Dropout') return `    keras.layers.Dropout(${l.dropoutRate ?? 0.2})`;
          if (l.kind === 'Dense') return `    keras.layers.Dense(${l.units}, activation="relu")`;
          return `    keras.layers.Dense(${l.units})  # Output layer ${idx}`;
        })
        .join(',\n');

      return `from tensorflow import keras\n\nmodel = keras.Sequential([\n${body}\n])\nmodel.compile(optimizer="adam", loss="mse", metrics=["mae"])\nmodel.summary()`;
    }

    // PyTorch dynamic code generation
    const initLines: string[] = [];
    const fwdLines: string[] = [];
    let curIn = D;
    let is3D = true;

    layers.forEach((l, idx) => {
      if (l.kind === 'Input') return;
      if (l.kind === 'LSTM' || l.kind === 'GRU' || l.kind === 'RNN' || l.kind === 'Bidirectional') {
        const cls = l.kind === 'GRU' ? 'nn.GRU' : l.kind === 'RNN' ? 'nn.RNN' : 'nn.LSTM';
        const bi = l.kind === 'Bidirectional' ? ', bidirectional=True' : '';
        initLines.push(`        self.layer_${idx} = ${cls}(input_size=${curIn}, hidden_size=${l.units}, batch_first=True${bi})`);
        fwdLines.push(`        x, _ = self.layer_${idx}(x)`);
        if (!l.returnSequences) {
          fwdLines.push(`        x = x[:, -1, :]  # take final time step`);
          is3D = false;
        }
        curIn = l.kind === 'Bidirectional' ? l.units * 2 : l.units;
      } else if (l.kind === 'Dropout') {
        initLines.push(`        self.layer_${idx} = nn.Dropout(${l.dropoutRate ?? 0.2})`);
        fwdLines.push(`        x = self.layer_${idx}(x)`);
      } else if (l.kind === 'Dense') {
        initLines.push(`        self.layer_${idx} = nn.Linear(${curIn}, ${l.units})`);
        fwdLines.push(`        x = torch.relu(self.layer_${idx}(x))`);
        curIn = l.units;
      } else if (l.kind === 'Output') {
        initLines.push(`        self.layer_${idx} = nn.Linear(${curIn}, ${l.units})`);
        fwdLines.push(`        x = self.layer_${idx}(x)`);
        curIn = l.units;
      }
    });
    void is3D;

    return `import torch\nimport torch.nn as nn\n\nclass CustomSequenceModel(nn.Module):\n    def __init__(self):\n        super().__init__()\n${initLines.join('\n')}\n\n    def forward(self, x):\n${fwdLines.join('\n')}\n        return x\n\nmodel = CustomSequenceModel()\nsample = torch.randn(8, ${T}, ${D})\nprint("Output shape:", model(sample).shape)\nprint("Total params:", sum(p.numel() for p in model.parameters()))`;
  }, [layers, framework, hasError]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Visual Neural Network Architecture Builder</h1>
          <p className="text-sm text-[var(--text-secondary)]">
            Add, reorder, and configure layers with automatic tensor-shape validation, parameter counting, and live PyTorch / Keras export.
          </p>
        </div>
        <div className="text-xs font-mono px-3 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-strong)]">
          Total Trainable Params: <strong className="text-[var(--accent-cyan)]">{totalParams.toLocaleString()}</strong>
        </div>
      </div>

      {/* Add Layer Palette */}
      <div className="lab-card p-3 flex flex-wrap items-center gap-2 text-xs">
        <span className="font-bold text-[var(--text-muted)] mr-1">Add Layer:</span>
        {(['RNN', 'LSTM', 'GRU', 'Bidirectional', 'Dropout', 'Dense', 'Output'] as LayerKind[]).map((kind) => (
          <button
            key={kind}
            type="button"
            onClick={() => addLayer(kind)}
            className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] hover:border-[var(--accent-cyan)] font-medium"
          >
            <Plus className="w-3 h-3" /> {kind}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Visual Pipeline Stack */}
        <div className="xl:col-span-7 space-y-2.5">
          {analysis.map((item, idx) => {
            const { layer } = item;
            return (
              <div key={layer.id} className="space-y-1">
                <div
                  className={`lab-card p-3.5 text-xs border ${
                    item.error ? 'border-rose-500 bg-rose-500/5' : 'border-[var(--border-subtle)]'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-[var(--bg-elevated)]">
                        #{idx + 1}
                      </span>
                      <strong className="text-sm text-[var(--accent-cyan)]">{layer.kind}</strong>
                      <span className="font-mono text-[11px] text-[var(--text-muted)]">
                        {item.inputShape} → {item.outputShape}
                      </span>
                    </div>

                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-[11px] px-2 py-0.5 rounded bg-[var(--bg-elevated)]">
                        {item.params.toLocaleString()} params
                      </span>
                      <button
                        type="button"
                        onClick={() => moveLayer(idx, -1)}
                        disabled={idx === 0}
                        className="p-1 rounded border border-[var(--border-subtle)] disabled:opacity-30"
                        aria-label="Move layer up"
                      >
                        <ArrowUp className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        onClick={() => moveLayer(idx, 1)}
                        disabled={idx === layers.length - 1}
                        className="p-1 rounded border border-[var(--border-subtle)] disabled:opacity-30"
                        aria-label="Move layer down"
                      >
                        <ArrowDown className="w-3 h-3" />
                      </button>
                      {idx > 0 && (
                        <button
                          type="button"
                          onClick={() => setLayers((prev) => prev.filter((x) => x.id !== layer.id))}
                          className="p-1 rounded border badge-rose"
                          aria-label="Remove layer"
                        >
                          <Trash2 className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Layer-Specific Controls */}
                  <div className="flex flex-wrap gap-3 mt-2.5 pt-2 border-t border-[var(--border-subtle)]/50">
                    {layer.kind === 'Input' && (
                      <>
                        <label className="flex items-center gap-1.5">
                          <span>Seq Length T:</span>
                          <input
                            type="number"
                            min={1}
                            max={128}
                            value={layer.seqLen || 12}
                            onChange={(e) =>
                              setLayers((prev) =>
                                prev.map((x) => (x.id === layer.id ? { ...x, seqLen: parseInt(e.target.value, 10) || 1 } : x))
                              )
                            }
                            className="w-16 px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
                          />
                        </label>
                        <label className="flex items-center gap-1.5">
                          <span>Features D:</span>
                          <input
                            type="number"
                            min={1}
                            max={64}
                            value={layer.features || 1}
                            onChange={(e) =>
                              setLayers((prev) =>
                                prev.map((x) => (x.id === layer.id ? { ...x, features: parseInt(e.target.value, 10) || 1 } : x))
                              )
                            }
                            className="w-16 px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
                          />
                        </label>
                      </>
                    )}

                    {(layer.kind === 'RNN' ||
                      layer.kind === 'LSTM' ||
                      layer.kind === 'GRU' ||
                      layer.kind === 'Bidirectional' ||
                      layer.kind === 'Dense' ||
                      layer.kind === 'Output') && (
                      <label className="flex items-center gap-1.5">
                        <span>Units:</span>
                        <input
                          type="number"
                          min={1}
                          max={256}
                          value={layer.units}
                          onChange={(e) =>
                            setLayers((prev) =>
                              prev.map((x) => (x.id === layer.id ? { ...x, units: parseInt(e.target.value, 10) || 1 } : x))
                            )
                          }
                          className="w-16 px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
                        />
                      </label>
                    )}

                    {(layer.kind === 'RNN' || layer.kind === 'LSTM' || layer.kind === 'GRU' || layer.kind === 'Bidirectional') && (
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={Boolean(layer.returnSequences)}
                          onChange={(e) =>
                            setLayers((prev) =>
                              prev.map((x) => (x.id === layer.id ? { ...x, returnSequences: e.target.checked } : x))
                            )
                          }
                        />
                        <span>Return Sequences (3D output)</span>
                      </label>
                    )}

                    {layer.kind === 'Dropout' && (
                      <label className="flex items-center gap-1.5">
                        <span>Rate:</span>
                        <input
                          type="number"
                          min={0.05}
                          max={0.7}
                          step={0.05}
                          value={layer.dropoutRate ?? 0.2}
                          onChange={(e) =>
                            setLayers((prev) =>
                              prev.map((x) => (x.id === layer.id ? { ...x, dropoutRate: parseFloat(e.target.value) || 0 } : x))
                            )
                          }
                          className="w-16 px-1.5 py-0.5 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
                        />
                      </label>
                    )}
                  </div>

                  {item.error && (
                    <div role="alert" className="mt-2 p-2 rounded border badge-rose text-[11px]">
                      {item.error}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* Live Generated Code */}
        <div className="xl:col-span-5 lab-card p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex gap-1.5">
              {(['pytorch', 'keras'] as const).map((fw) => (
                <button
                  key={fw}
                  type="button"
                  onClick={() => setFramework(fw)}
                  className={`px-3 py-1 rounded-lg text-xs font-semibold capitalize ${
                    framework === fw
                      ? 'bg-[var(--accent-blue)] text-white'
                      : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
                  }`}
                >
                  {fw === 'pytorch' ? 'PyTorch' : 'TensorFlow / Keras'}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(generatedCode);
                setCopied(true);
                setTimeout(() => setCopied(false), 1500);
              }}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs"
            >
              {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copied ? 'Copied' : 'Copy Code'}</span>
            </button>
          </div>
          <pre className="p-3.5 rounded-xl bg-[#060b18] text-slate-200 border border-[var(--border-subtle)] text-xs font-mono overflow-x-auto leading-relaxed">
            {generatedCode}
          </pre>
        </div>
      </div>
    </div>
  );
};
