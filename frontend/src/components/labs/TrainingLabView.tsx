import React, { useState } from 'react';
import { Loader2, Play } from 'lucide-react';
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
import { useLab } from '../../context/LabContext';
import {
  generateDatasetSeries,
  LocalTrainingOutput,
  trainLocalLSTM,
} from '../../math/lstmEngine';
import { runBackendTraining } from '../../services/apiClient';

type DatasetKind = 'sine_wave' | 'temperature' | 'energy' | 'stock_synthetic';

export const TrainingLabView: React.FC = () => {
  const { backendHealth } = useLab();

  const [dataset, setDataset] = useState<DatasetKind>('sine_wave');
  const [architecture, setArchitecture] = useState<'lstm' | 'gru' | 'rnn' | 'stacked_lstm' | 'bilstm'>('lstm');
  const [epochs, setEpochs] = useState(30);
  const [learningRate, setLearningRate] = useState(0.015);
  const [batchSize, setBatchSize] = useState(16);
  const [hiddenUnits, setHiddenUnits] = useState(16);
  const [numLayers, setNumLayers] = useState(1);
  const [sequenceLength, setSequenceLength] = useState(8);
  const [dropout, setDropout] = useState(0.0);
  const [optimizer, setOptimizer] = useState<'adam' | 'sgd' | 'rmsprop'>('adam');
  const [lossFn, setLossFn] = useState<'mse' | 'mae'>('mse');

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<(LocalTrainingOutput & { paramCount?: number }) | null>(() => {
    const s = generateDatasetSeries('sine_wave', 100);
    return trainLocalLSTM({
      series: s.values,
      sequenceLength: 8,
      hiddenUnits: 3,
      epochs: 15,
      learningRate: 0.04,
    });
  });

  const handleTrain = async () => {
    setLoading(true);
    setError(null);
    try {
      if (backendHealth.online) {
        const res = await runBackendTraining({
          dataset,
          sequenceLength,
          hiddenUnits,
          numLayers,
          epochs,
          batchSize,
          learningRate,
          dropout,
          optimizer,
          lossFn,
          architecture,
        });
        setResult(res);
      } else {
        const s = generateDatasetSeries(dataset, 110);
        const res = trainLocalLSTM({
          series: s.values,
          sequenceLength,
          hiddenUnits: Math.min(hiddenUnits, 6),
          epochs: Math.min(epochs, 40),
          learningRate,
        });
        setResult(res);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Training failed');
    } finally {
      setLoading(false);
    }
  };

  const predChartData =
    result?.valActuals.map((actual, i) => ({
      idx: i + 1,
      actual: Number(actual.toFixed(4)),
      predicted: Number((result.valPredictions[i] ?? 0).toFixed(4)),
      residual: Number(((result.valPredictions[i] ?? 0) - actual).toFixed(4)),
    })) || [];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">LSTM Model Training Laboratory</h1>
          <p className="text-sm text-[var(--text-secondary)]">
            Prepare chronological sequences without data leakage, tune hyperparameters, train real PyTorch models, and analyze residuals.
          </p>
        </div>
        <button
          type="button"
          onClick={handleTrain}
          disabled={loading}
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-[var(--accent-blue)] text-white font-semibold text-xs shadow-md disabled:opacity-60"
        >
          {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-current" />}
          <span>{loading ? 'Training Model...' : backendHealth.online ? 'Train PyTorch Model' : 'Train Local LSTM'}</span>
        </button>
      </div>

      {/* Dataset Prep Checklist Banner */}
      <section className="lab-card p-4 space-y-2 text-xs">
        <div className="font-bold uppercase text-[var(--accent-cyan)]">
          Dataset Preparation & Data Leakage Prevention Pipeline
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-2">
          {[
            '1. Clean & Interpolate Missing Ticks',
            '2. Chronological Split (75% Train / 25% Val)',
            '3. Fit Scaler ONLY on Train Slice',
            '4. Sliding Window (X: T steps -> y: next)',
            '5. Clip Gradients & Track Val Loss',
          ].map((step) => (
            <div key={step} className="lab-elevated p-2.5 font-medium text-[var(--text-secondary)]">
              {step}
            </div>
          ))}
        </div>
      </section>

      {/* Hyperparameter Controls */}
      <section className="lab-card p-4 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3 text-xs">
        <div>
          <label htmlFor="tr-dataset" className="block font-semibold mb-1">Dataset</label>
          <select
            id="tr-dataset"
            value={dataset}
            onChange={(e) => setDataset(e.target.value as DatasetKind)}
            className="w-full px-2 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
          >
            <option value="sine_wave">Harmonic Sine Wave</option>
            <option value="temperature">Weather Temperature (°C)</option>
            <option value="energy">Energy Load (kWh)</option>
            <option value="stock_synthetic">Synthetic Index (Demo)</option>
          </select>
        </div>

        <div>
          <label htmlFor="tr-arch" className="block font-semibold mb-1">Architecture</label>
          <select
            id="tr-arch"
            value={architecture}
            onChange={(e) => setArchitecture(e.target.value as typeof architecture)}
            className="w-full px-2 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
          >
            <option value="lstm">Standard LSTM</option>
            <option value="stacked_lstm">Stacked LSTM (2+ layers)</option>
            <option value="bilstm">Bidirectional LSTM</option>
            <option value="gru">GRU</option>
            <option value="rnn">Simple RNN</option>
          </select>
        </div>

        <div>
          <label htmlFor="tr-epochs" className="block font-semibold mb-1">Epochs ({epochs})</label>
          <input
            id="tr-epochs"
            type="number"
            min={5}
            max={100}
            value={epochs}
            onChange={(e) => setEpochs(parseInt(e.target.value, 10) || 20)}
            className="w-full px-2 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
          />
        </div>

        <div>
          <label htmlFor="tr-lr" className="block font-semibold mb-1">Learning Rate</label>
          <input
            id="tr-lr"
            type="number"
            step={0.002}
            min={0.001}
            max={0.5}
            value={learningRate}
            onChange={(e) => setLearningRate(parseFloat(e.target.value) || 0.01)}
            className="w-full px-2 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
          />
        </div>

        <div>
          <label htmlFor="tr-hidden" className="block font-semibold mb-1">Hidden Units</label>
          <input
            id="tr-hidden"
            type="number"
            min={2}
            max={64}
            value={hiddenUnits}
            onChange={(e) => setHiddenUnits(parseInt(e.target.value, 10) || 8)}
            className="w-full px-2 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
          />
        </div>

        <div>
          <label htmlFor="tr-seq" className="block font-semibold mb-1">Sequence Length T</label>
          <input
            id="tr-seq"
            type="number"
            min={3}
            max={24}
            value={sequenceLength}
            onChange={(e) => setSequenceLength(parseInt(e.target.value, 10) || 8)}
            className="w-full px-2 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
          />
        </div>

        <div>
          <label htmlFor="tr-layers" className="block font-semibold mb-1">LSTM Layers</label>
          <input
            id="tr-layers"
            type="number"
            min={1}
            max={3}
            value={numLayers}
            onChange={(e) => setNumLayers(parseInt(e.target.value, 10) || 1)}
            className="w-full px-2 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
          />
        </div>

        <div>
          <label htmlFor="tr-batch" className="block font-semibold mb-1">Batch Size</label>
          <input
            id="tr-batch"
            type="number"
            min={4}
            max={64}
            value={batchSize}
            onChange={(e) => setBatchSize(parseInt(e.target.value, 10) || 16)}
            className="w-full px-2 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
          />
        </div>

        <div>
          <label htmlFor="tr-drop" className="block font-semibold mb-1">Dropout ({dropout})</label>
          <input
            id="tr-drop"
            type="range"
            min={0}
            max={0.5}
            step={0.05}
            value={dropout}
            onChange={(e) => setDropout(parseFloat(e.target.value))}
            className="w-full mt-1.5"
          />
        </div>

        <div>
          <label htmlFor="tr-opt" className="block font-semibold mb-1">Optimizer</label>
          <select
            id="tr-opt"
            value={optimizer}
            onChange={(e) => setOptimizer(e.target.value as typeof optimizer)}
            className="w-full px-2 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
          >
            <option value="adam">Adam</option>
            <option value="sgd">SGD (Momentum)</option>
            <option value="rmsprop">RMSprop</option>
          </select>
        </div>

        <div>
          <label htmlFor="tr-loss" className="block font-semibold mb-1">Loss Function</label>
          <select
            id="tr-loss"
            value={lossFn}
            onChange={(e) => setLossFn(e.target.value as typeof lossFn)}
            className="w-full px-2 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
          >
            <option value="mse">MSE (L2)</option>
            <option value="mae">MAE (L1)</option>
          </select>
        </div>
      </section>

      {error && (
        <div role="alert" className="p-3 rounded-lg border badge-rose text-xs">
          {error}
        </div>
      )}

      {result && (
        <>
          {/* Source Banner + Metrics */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs px-3 py-2 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]">
            <span>
              <strong>Execution Source:</strong>{' '}
              <span className="text-[var(--accent-cyan)]">{result.sourceLabel}</span>
            </span>
            {result.paramCount && <span className="font-mono">Trainable Parameters: {result.paramCount}</span>}
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            {[
              { label: 'MAE (Mean Abs Error)', val: result.metrics.mae.toFixed(4), note: 'Average error magnitude in original units; robust to outliers.' },
              { label: 'MSE (Mean Sq Error)', val: result.metrics.mse.toFixed(4), note: 'Penalizes large spike errors quadratically.' },
              { label: 'RMSE (Root MSE)', val: result.metrics.rmse.toFixed(4), note: 'Error standard scale in original units; sensitive to big misses.' },
              { label: 'R² (Variance Explained)', val: result.metrics.r2.toFixed(4), note: '1.0 is perfect; can look inflated on monotonic trends—check residuals!' },
            ].map((m) => (
              <div key={m.label} className="lab-card p-4 space-y-1">
                <div className="text-[var(--text-muted)] font-semibold">{m.label}</div>
                <div className="text-xl font-mono font-bold text-[var(--accent-cyan)]">{m.val}</div>
                <div className="text-[11px] text-[var(--text-secondary)]">{m.note}</div>
              </div>
            ))}
          </div>

          {/* 3 Charts: Loss, Prediction vs Actual, Residuals */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="lab-card p-4">
              <div className="text-xs font-bold mb-2">Training vs Validation Loss</div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={result.history}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                    <XAxis dataKey="epoch" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-strong)', color: 'var(--text-primary)', fontSize: 11 }} />
                    <Line type="monotone" dataKey="trainLoss" name="Train Loss" stroke="#3b82f6" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="valLoss" name="Val Loss" stroke="#22d3ee" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="lab-card p-4">
              <div className="text-xs font-bold mb-2">Validation: Actual vs Predicted</div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={predChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                    <XAxis dataKey="idx" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-strong)', color: 'var(--text-primary)', fontSize: 11 }} />
                    <Line type="monotone" dataKey="actual" name="Actual" stroke="#34d399" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="predicted" name="Predicted" stroke="#fbbf24" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="lab-card p-4">
              <div className="text-xs font-bold mb-2">Residual Errors (Predicted − Actual)</div>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={predChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                    <XAxis dataKey="idx" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} />
                    <Tooltip contentStyle={{ backgroundColor: 'var(--bg-surface)', borderColor: 'var(--border-strong)', color: 'var(--text-primary)', fontSize: 11 }} />
                    <Bar dataKey="residual" name="Residual" fill="#fb7185" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
