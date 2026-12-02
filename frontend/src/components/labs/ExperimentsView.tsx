import React, { useState } from 'react';
import { Download, Loader2, Play, Save } from 'lucide-react';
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
import { EXPERIMENTS_CATALOG } from '../../data/experimentsData';
import {
  createPresetLSTM,
  generateDatasetSeries,
  lstmForwardSequence,
  trainLocalLSTM,
} from '../../math/lstmEngine';
import { runBackendTraining } from '../../services/apiClient';

export const ExperimentsView: React.FC = () => {
  const { state, backendHealth, saveExperimentRun } = useLab();
  const [selIdx, setSelIdx] = useState(0);
  const exp = EXPERIMENTS_CATALOG[selIdx];

  const [forgetBias, setForgetBias] = useState(exp.defaultParams.forgetBias);
  const [inputBias, setInputBias] = useState(exp.defaultParams.inputBias);
  const [outputBias, setOutputBias] = useState(exp.defaultParams.outputBias);
  const [seqLength, setSeqLength] = useState(exp.defaultParams.seqLength);
  const [hiddenUnits, setHiddenUnits] = useState(exp.defaultParams.hiddenUnits);
  const [learningRate, setLearningRate] = useState(exp.defaultParams.learningRate);
  const [arch, setArch] = useState(exp.defaultParams.architecture);

  const [running, setRunning] = useState(false);
  const [runChart, setRunChart] = useState<Array<{ x: number; seriesA: number; seriesB: number }>>([]);
  const [summaryText, setSummaryText] = useState<string>('');
  const [notes, setNotes] = useState<string>('');

  const selectExperiment = (idx: number) => {
    const e = EXPERIMENTS_CATALOG[idx];
    setSelIdx(idx);
    setForgetBias(e.defaultParams.forgetBias);
    setInputBias(e.defaultParams.inputBias);
    setOutputBias(e.defaultParams.outputBias);
    setSeqLength(e.defaultParams.seqLength);
    setHiddenUnits(e.defaultParams.hiddenUnits);
    setLearningRate(e.defaultParams.learningRate);
    setArch(e.defaultParams.architecture);
    setRunChart([]);
    setSummaryText('');
  };

  const handleRunExperiment = async () => {
    setRunning(true);
    try {
      // Experiments 1..5 test single-cell / gate trajectory dynamics across steps
      if (exp.experimentNumber <= 5) {
        const p = createPresetLSTM(1, 1);
        p.weights.forget.b = [forgetBias];
        p.weights.input.b = [inputBias];
        p.weights.output.b = [outputBias];
        const seq = Array.from({ length: seqLength }, (_, i) => [i === 0 ? 1.0 : i === 2 ? 0.8 : 0.0]);
        const traces = lstmForwardSequence(seq, p.weights, [0.3], [1.0]);
        setRunChart(
          traces.map((tr, i) => ({
            x: i + 1,
            seriesA: Number(tr.C_t[0].toFixed(4)),
            seriesB: Number(tr.h_t[0].toFixed(4)),
          }))
        );
        const last = traces[traces.length - 1];
        setSummaryText(
          `Final C_${seqLength}=${last.C_t[0].toFixed(4)}, h_${seqLength}=${last.h_t[0].toFixed(4)}, f=${last.f_t[0].toFixed(3)}, i=${last.i_t[0].toFixed(3)}, o=${last.o_t[0].toFixed(3)}`
        );
      } else {
        // Experiments 6..12 run real training comparison
        if (backendHealth.online) {
          const res = await runBackendTraining({
            dataset: exp.experimentNumber === 8 ? 'energy' : 'temperature',
            sequenceLength: seqLength,
            hiddenUnits,
            numLayers: arch === 'stacked_lstm' ? 2 : 1,
            epochs: exp.experimentNumber === 10 ? 45 : 25,
            batchSize: 16,
            learningRate,
            dropout: 0,
            optimizer: 'adam',
            lossFn: 'mse',
            architecture: arch,
          });
          setRunChart(
            res.history.map((h: { epoch: number; trainLoss: number; valLoss: number }) => ({
              x: h.epoch,
              seriesA: h.trainLoss,
              seriesB: h.valLoss,
            }))
          );
          setSummaryText(
            `[${arch.toUpperCase()}] Val RMSE=${res.metrics.rmse.toFixed(4)}, R²=${res.metrics.r2.toFixed(4)}, Params=${res.paramCount}`
          );
        } else {
          const s = generateDatasetSeries('temperature', 110).values;
          const res = trainLocalLSTM({
            series: s,
            sequenceLength: seqLength,
            hiddenUnits: Math.min(hiddenUnits, 6),
            epochs: 22,
            learningRate,
          });
          setRunChart(
            res.history.map((h) => ({
              x: h.epoch,
              seriesA: h.trainLoss,
              seriesB: h.valLoss,
            }))
          );
          setSummaryText(`[Local TS LSTM] Val RMSE=${res.metrics.rmse.toFixed(4)}, R²=${res.metrics.r2.toFixed(4)}`);
        }
      }
    } finally {
      setRunning(false);
    }
  };

  const handleSaveRun = () => {
    if (!summaryText) return;
    saveExperimentRun({
      id: `run-${Date.now()}`,
      experimentId: exp.id,
      title: `Exp ${exp.experimentNumber}: ${exp.title}`,
      timestamp: new Date().toISOString(),
      params: { forgetBias, inputBias, outputBias, seqLength, hiddenUnits, learningRate, arch },
      summaryMetric: summaryText,
      notes: notes || exp.conclusionTemplate,
    });
  };

  const handleExportReport = () => {
    const md = `# Experiment ${exp.experimentNumber}: ${exp.title}
**Research Question:** ${exp.researchQuestion}
**Hypothesis:** ${exp.hypothesis}
**Parameters:** forgetBias=${forgetBias}, inputBias=${inputBias}, outputBias=${outputBias}, seqLength=${seqLength}, hiddenUnits=${hiddenUnits}, lr=${learningRate}, arch=${arch}
**Results:** ${summaryText || 'Not run yet'}
**Interpretation:** ${exp.interpretationGuide}
**Conclusion:** ${notes || exp.conclusionTemplate}
`;
    const blob = new Blob([md], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${exp.id}-report.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Experiment & Research Laboratory (12 Structured Experiments)</h1>
        <p className="text-sm text-[var(--text-secondary)]">
          Conduct controlled experiments, save configurations to compare outcomes side-by-side, and export scientific lab reports.
        </p>
      </div>

      {/* Experiment Tabs */}
      <div className="flex flex-wrap gap-1.5">
        {EXPERIMENTS_CATALOG.map((e, i) => {
          const done = state.completedExperiments.includes(e.id);
          return (
            <button
              key={e.id}
              type="button"
              onClick={() => selectExperiment(i)}
              className={`px-2.5 py-1.5 rounded-lg text-xs font-medium border ${
                selIdx === i
                  ? 'bg-[var(--accent-blue)] text-white border-transparent'
                  : done
                    ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                    : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)]'
              }`}
            >
              #{e.experimentNumber}. {e.title}
            </button>
          );
        })}
      </div>

      {/* Scientific Protocol + Controls */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-6 lab-card p-5 space-y-3 text-xs">
          <h2 className="text-lg font-bold text-[var(--accent-cyan)]">
            Experiment {exp.experimentNumber}: {exp.title}
          </h2>
          <div><strong>Research Question:</strong> {exp.researchQuestion}</div>
          <div><strong>Hypothesis:</strong> {exp.hypothesis}</div>
          <div className="lab-elevated p-3 space-y-1">
            <div><strong>Independent Variable:</strong> {exp.variables.independent}</div>
            <div><strong>Dependent Variable:</strong> {exp.variables.dependent}</div>
            <div><strong>Controlled Variables:</strong> {exp.variables.controlled}</div>
          </div>
          <div>
            <strong>Procedure:</strong>
            <ol className="list-decimal pl-5 mt-1 space-y-0.5 text-[var(--text-secondary)]">
              {exp.procedure.map((p) => (
                <li key={p}>{p}</li>
              ))}
            </ol>
          </div>
          <div className="p-3 rounded-lg bg-cyan-500/10 border border-cyan-500/30">
            <strong>Interpretation Guide:</strong> {exp.interpretationGuide}
          </div>
        </div>

        <div className="xl:col-span-6 lab-card p-5 space-y-4 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-base font-bold">Experimental Setup & Live Runner</h3>
            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={handleRunExperiment}
                disabled={running}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[var(--accent-blue)] text-white font-semibold"
              >
                {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                Run Experiment
              </button>
              <button
                type="button"
                onClick={handleSaveRun}
                disabled={!summaryText}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] disabled:opacity-40"
              >
                <Save className="w-3.5 h-3.5" /> Save Run
              </button>
              <button
                type="button"
                onClick={handleExportReport}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
              >
                <Download className="w-3.5 h-3.5" /> Export Report
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
            <label className="block">
              <span className="text-[11px]">Forget Bias b_f</span>
              <input type="number" step={0.25} value={forgetBias} onChange={(e) => setForgetBias(parseFloat(e.target.value) || 0)} className="w-full mt-0.5 px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono" />
            </label>
            <label className="block">
              <span className="text-[11px]">Input Bias b_i</span>
              <input type="number" step={0.25} value={inputBias} onChange={(e) => setInputBias(parseFloat(e.target.value) || 0)} className="w-full mt-0.5 px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono" />
            </label>
            <label className="block">
              <span className="text-[11px]">Output Bias b_o</span>
              <input type="number" step={0.25} value={outputBias} onChange={(e) => setOutputBias(parseFloat(e.target.value) || 0)} className="w-full mt-0.5 px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono" />
            </label>
            <label className="block">
              <span className="text-[11px]">Sequence Length T</span>
              <input type="number" min={3} max={24} value={seqLength} onChange={(e) => setSeqLength(parseInt(e.target.value, 10) || 6)} className="w-full mt-0.5 px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono" />
            </label>
            <label className="block">
              <span className="text-[11px]">Hidden Units</span>
              <input type="number" min={2} max={32} value={hiddenUnits} onChange={(e) => setHiddenUnits(parseInt(e.target.value, 10) || 8)} className="w-full mt-0.5 px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono" />
            </label>
            <label className="block">
              <span className="text-[11px]">Architecture</span>
              <select value={arch} onChange={(e) => setArch(e.target.value as typeof arch)} className="w-full mt-0.5 px-2 py-1 rounded border border-[var(--border-subtle)] bg-[var(--bg-elevated)]">
                <option value="lstm">LSTM</option>
                <option value="rnn">Simple RNN</option>
                <option value="gru">GRU</option>
                <option value="stacked_lstm">Stacked LSTM</option>
              </select>
            </label>
          </div>

          {summaryText && (
            <div className="p-2.5 rounded-lg bg-emerald-500/10 border border-emerald-500/40 font-mono text-emerald-300">
              {summaryText}
            </div>
          )}

          {runChart.length > 0 && (
            <div className="h-48 lab-elevated p-2">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={runChart}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                  <XAxis dataKey="x" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                  <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} />
                  <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 11 }} />
                  <Line type="monotone" dataKey="seriesA" name={exp.experimentNumber <= 5 ? 'Cell State C_t' : 'Train Loss'} stroke="#22d3ee" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="seriesB" name={exp.experimentNumber <= 5 ? 'Hidden State h_t' : 'Val Loss'} stroke="#fbbf24" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}

          <div>
            <label htmlFor="exp-conclusion" className="block font-semibold mb-1">Your Conclusion Notes</label>
            <input
              id="exp-conclusion"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder={exp.conclusionTemplate}
              className="w-full px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
            />
          </div>
        </div>
      </div>

      {/* Saved Runs Comparison Table */}
      {state.savedExperimentRuns.length > 0 && (
        <section className="lab-card p-5 space-y-3">
          <h2 className="text-base font-bold">Saved Experiment Runs Comparison ({state.savedExperimentRuns.length})</h2>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                  <th scope="col" className="py-2 pr-3">Experiment</th>
                  <th scope="col" className="py-2 pr-3">Parameters</th>
                  <th scope="col" className="py-2 pr-3">Measured Results</th>
                  <th scope="col" className="py-2">Conclusion</th>
                </tr>
              </thead>
              <tbody>
                {state.savedExperimentRuns.map((run) => (
                  <tr key={run.id} className="border-b border-[var(--border-subtle)]/40">
                    <th scope="row" className="py-2 pr-3 font-semibold">{run.title}</th>
                    <td className="py-2 pr-3 font-mono text-[11px]">
                      arch={String(run.params.arch)}, T={String(run.params.seqLength)}, H={String(run.params.hiddenUnits)}, b_f={String(run.params.forgetBias)}
                    </td>
                    <td className="py-2 pr-3 font-mono text-[var(--accent-cyan)]">{run.summaryMetric}</td>
                    <td className="py-2 text-[var(--text-secondary)]">{run.notes}</td>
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
