import React, { useMemo, useState } from 'react';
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
import { REAL_WORLD_APPLICATIONS } from '../../data/applicationsAndProjectsData';
import { generateDatasetSeries, trainLocalLSTM } from '../../math/lstmEngine';
import {
  analyzeSentimentBackend,
  generateTextBackend,
  runBackendTraining,
} from '../../services/apiClient';

export const ApplicationsView: React.FC = () => {
  const { backendHealth } = useLab();
  const [selectedIdx, setSelectedIdx] = useState(0);
  const app = REAL_WORLD_APPLICATIONS[selectedIdx];

  // Time-series / Weather / Stock / Energy state
  const [weatherChannel, setWeatherChannel] = useState<'Temperature' | 'Humidity' | 'Rainfall' | 'Wind Speed'>('Temperature');
  const [forecastData, setForecastData] = useState<{
    actuals: number[];
    preds: number[];
    rmse: number;
    r2: number;
    source: string;
  } | null>(null);
  const [loadingApp, setLoadingApp] = useState(false);

  // Text generation state
  const [corpus, setCorpus] = useState(
    'long short term memory networks remember context across long sequences using forget gates and cell states. '
  );
  const [seedText, setSeedText] = useState('long short');
  const [textGenResult, setTextGenResult] = useState<{
    generatedText: string;
    vocabSize: number;
    sourceLabel: string;
    firstStepTopProbs?: Array<Array<{ char: string; prob: number }>>;
  } | null>(null);

  // Sentiment state
  const [sentence, setSentence] = useState('i love how clearly the lstm remembers long sequences');
  const [sentimentRes, setSentimentRes] = useState<{
    tokens: string[];
    positiveProbability: number;
    label: string;
    hiddenStateNorms: number[];
    sourceLabel: string;
  } | null>(null);

  // Speech spectrogram state
  const [audioPattern, setAudioPattern] = useState<'vowel' | 'chirp' | 'percussion'>('chirp');

  const spectrogramGrid = useMemo(() => {
    const frames = 16;
    const bins = 8;
    const grid: number[][] = [];
    for (let b = bins - 1; b >= 0; b--) {
      const row: number[] = [];
      for (let t = 0; t < frames; t++) {
        let energy = 0.08;
        if (audioPattern === 'vowel') {
          if (b === 1 || b === 4) energy = 0.85 - 0.05 * Math.sin(t * 0.5);
        } else if (audioPattern === 'chirp') {
          const targetBin = (t / frames) * (bins - 1);
          energy = Math.exp(-Math.pow(b - targetBin, 2) / 1.4);
        } else {
          energy = t === 3 || t === 11 ? 0.92 : 0.12;
        }
        row.push(Number(energy.toFixed(2)));
      }
      grid.push(row);
    }
    return grid;
  }, [audioPattern]);

  const runForecastDemo = async () => {
    setLoadingApp(true);
    try {
      const kind =
        app.interactiveMode === 'weather'
          ? 'temperature'
          : app.interactiveMode === 'energy'
            ? 'energy'
            : app.interactiveMode === 'stock'
              ? 'stock_synthetic'
              : 'sine_wave';

      let customSeries: number[] | undefined;
      if (app.interactiveMode === 'weather') {
        const base = generateDatasetSeries('temperature', 120).values;
        if (weatherChannel === 'Humidity') customSeries = base.map((t, i) => Number((78 - (t - 20) * 2.2 + Math.sin(i * 0.4) * 3).toFixed(2)));
        else if (weatherChannel === 'Rainfall') customSeries = base.map((_, i) => (i % 17 < 3 ? Number((4.5 - (i % 3) * 1.2).toFixed(2)) : 0.1));
        else if (weatherChannel === 'Wind Speed') customSeries = base.map((_, i) => Number((14 + 6 * Math.sin(i * 0.23) + 2 * Math.cos(i * 0.7)).toFixed(2)));
      }

      if (backendHealth.online) {
        const res = await runBackendTraining({
          dataset: customSeries ? 'custom' : kind,
          customSeries,
          sequenceLength: 10,
          hiddenUnits: 16,
          numLayers: 1,
          epochs: 25,
          batchSize: 16,
          learningRate: 0.015,
          dropout: 0,
          optimizer: 'adam',
          lossFn: 'mse',
          architecture: 'lstm',
        });
        setForecastData({
          actuals: res.valActuals,
          preds: res.valPredictions,
          rmse: res.metrics.rmse,
          r2: res.metrics.r2,
          source: res.sourceLabel,
        });
      } else {
        const s = customSeries || generateDatasetSeries(kind, 110).values;
        const res = trainLocalLSTM({
          series: s,
          sequenceLength: 8,
          hiddenUnits: 3,
          epochs: 20,
          learningRate: 0.035,
        });
        setForecastData({
          actuals: res.valActuals,
          preds: res.valPredictions,
          rmse: res.metrics.rmse,
          r2: res.metrics.r2,
          source: res.sourceLabel,
        });
      }
    } finally {
      setLoadingApp(false);
    }
  };

  const runTextGen = async () => {
    setLoadingApp(true);
    try {
      if (backendHealth.online) {
        const res = await generateTextBackend(corpus, seedText, 45);
        setTextGenResult(res);
      } else {
        // Honest bigram fallback when offline
        const clean = corpus.trim() || 'long short term memory ';
        let out = seedText || clean.slice(0, 8);
        for (let i = 0; i < 40; i++) {
          const last = out.slice(-1);
          const idx = clean.indexOf(last);
          const next = idx >= 0 && idx + 1 < clean.length ? clean[idx + 1] : clean[i % clean.length];
          out += next;
        }
        setTextGenResult({
          generatedText: out,
          vocabSize: new Set(clean).size,
          sourceLabel: 'Offline Bigram Preview (Start FastAPI Backend for PyTorch CharLSTM Training)',
        });
      }
    } finally {
      setLoadingApp(false);
    }
  };

  const runSentiment = async () => {
    setLoadingApp(true);
    try {
      if (backendHealth.online) {
        const res = await analyzeSentimentBackend(sentence);
        setSentimentRes(res);
      } else {
        const toks = sentence.toLowerCase().split(/\s+/).filter(Boolean);
        const pos = ['love', 'great', 'accurate', 'fast', 'clear', 'good', 'wonderful', 'excellent'];
        const neg = ['slow', 'broken', 'awful', 'bad', 'terrible', 'poor', 'fail', 'error'];
        let score = 0;
        const norms = toks.map((t) => {
          if (pos.includes(t)) score += 0.35;
          if (neg.includes(t)) score -= 0.4;
          return Number(Math.min(2.5, Math.abs(score) + 0.3).toFixed(3));
        });
        const prob = 1 / (1 + Math.exp(-score * 2));
        setSentimentRes({
          tokens: toks,
          positiveProbability: Number(prob.toFixed(4)),
          label: prob >= 0.5 ? 'Positive' : 'Negative',
          hiddenStateNorms: norms,
          sourceLabel: 'Offline Lexicon Preview (Start FastAPI Backend for Live PyTorch Sentiment LSTM)',
        });
      }
    } finally {
      setLoadingApp(false);
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold">Real-World Application Masterclass (7 Domains)</h1>
        <p className="text-sm text-[var(--text-secondary)]">
          Complete end-to-end case studies covering problem statements, preprocessing, math, PyTorch code, live demos, and domain limitations.
        </p>
      </div>

      {/* App Selector */}
      <div className="flex flex-wrap gap-1.5">
        {REAL_WORLD_APPLICATIONS.map((a, i) => (
          <button
            key={a.id}
            type="button"
            onClick={() => {
              setSelectedIdx(i);
              setForecastData(null);
            }}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold border ${
              selectedIdx === i
                ? 'bg-[var(--accent-blue)] text-white border-transparent'
                : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)]'
            }`}
          >
            {a.number}. {a.title}
          </button>
        ))}
      </div>

      {/* Interactive Domain Workbench */}
      <section className="lab-card p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-lg font-bold text-[var(--accent-cyan)]">
              Interactive Workbench: {app.title}
            </h2>
            <p className="text-xs text-[var(--text-secondary)] m-0">{app.tagline}</p>
          </div>
          {app.interactiveMode === 'stock' && (
            <span className="text-[11px] px-2.5 py-1 rounded-full bg-amber-500/15 border border-amber-500/40 text-amber-300 font-semibold">
              Educational Only — Not Investment Advice
            </span>
          )}
          {app.interactiveMode === 'weather' && (
            <span className="text-[11px] px-2.5 py-1 rounded-full bg-cyan-500/15 border border-cyan-500/40 text-cyan-300 font-semibold">
              Educational Forecast Demo ≠ Operational NWP
            </span>
          )}
        </div>

        {/* Time-series / Weather / Stock / Energy */}
        {(app.interactiveMode === 'timeseries' ||
          app.interactiveMode === 'weather' ||
          app.interactiveMode === 'stock' ||
          app.interactiveMode === 'energy') && (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center gap-3">
              {app.interactiveMode === 'weather' && (
                <div className="flex gap-1.5 text-xs">
                  {(['Temperature', 'Humidity', 'Rainfall', 'Wind Speed'] as const).map((ch) => (
                    <button
                      key={ch}
                      type="button"
                      onClick={() => setWeatherChannel(ch)}
                      className={`px-2.5 py-1 rounded-lg border ${
                        weatherChannel === ch
                          ? 'bg-[var(--accent-cyan)] text-slate-950 font-semibold border-transparent'
                          : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)]'
                      }`}
                    >
                      {ch}
                    </button>
                  ))}
                </div>
              )}
              <button
                type="button"
                onClick={runForecastDemo}
                disabled={loadingApp}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[var(--accent-blue)] text-white text-xs font-semibold"
              >
                {loadingApp ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                Run Live Forecast Experiment
              </button>
            </div>

            {forecastData && (
              <div className="space-y-3">
                <div className="text-xs flex flex-wrap justify-between gap-2 px-3 py-2 rounded-lg bg-[var(--bg-elevated)]">
                  <span>Source: <strong className="text-[var(--accent-cyan)]">{forecastData.source}</strong></span>
                  <span className="font-mono">RMSE: {forecastData.rmse.toFixed(4)} · R²: {forecastData.r2.toFixed(4)}</span>
                </div>
                <div className="h-56 lab-elevated p-3">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={forecastData.actuals.map((a, i) => ({
                        step: i + 1,
                        actual: Number(a.toFixed(3)),
                        predicted: Number((forecastData.preds[i] ?? 0).toFixed(3)),
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="step" stroke="#94a3b8" tick={{ fontSize: 10 }} />
                      <YAxis stroke="#94a3b8" tick={{ fontSize: 10 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 11 }} />
                      <Line type="monotone" dataKey="actual" stroke="#34d399" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="predicted" stroke="#fbbf24" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Text Generation */}
        {app.interactiveMode === 'textgen' && (
          <div className="space-y-3 text-xs">
            <div>
              <label htmlFor="tg-corpus" className="block font-semibold mb-1">Training Text Corpus</label>
              <textarea
                id="tg-corpus"
                rows={3}
                value={corpus}
                onChange={(e) => setCorpus(e.target.value)}
                className="w-full p-2.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
              />
            </div>
            <div className="flex flex-wrap gap-2 items-center">
              <label htmlFor="tg-seed" className="font-semibold">Seed Prefix:</label>
              <input
                id="tg-seed"
                value={seedText}
                onChange={(e) => setSeedText(e.target.value)}
                className="px-2.5 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] font-mono"
              />
              <button
                type="button"
                onClick={runTextGen}
                disabled={loadingApp}
                className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-[var(--accent-blue)] text-white font-semibold"
              >
                {loadingApp ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                Train & Generate
              </button>
            </div>
            {textGenResult && (
              <div className="lab-elevated p-3 space-y-2">
                <div className="text-[11px] text-[var(--accent-cyan)]">{textGenResult.sourceLabel} (Vocab={textGenResult.vocabSize})</div>
                <div className="p-2.5 rounded bg-[var(--bg-canvas)] font-mono text-sm">{textGenResult.generatedText}</div>
              </div>
            )}
          </div>
        )}

        {/* Sentiment Analysis */}
        {app.interactiveMode === 'sentiment' && (
          <div className="space-y-3 text-xs">
            <div className="flex flex-wrap gap-2">
              <input
                aria-label="Enter sentence for sentiment classification"
                value={sentence}
                onChange={(e) => setSentence(e.target.value)}
                className="flex-1 min-w-[220px] px-3 py-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
              />
              <button
                type="button"
                onClick={runSentiment}
                disabled={loadingApp}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[var(--accent-blue)] text-white font-semibold"
              >
                {loadingApp ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
                Classify Sentiment
              </button>
            </div>
            {sentimentRes && (
              <div className="lab-elevated p-4 space-y-3">
                <div className="flex justify-between items-center">
                  <span>Source: <strong className="text-[var(--accent-cyan)]">{sentimentRes.sourceLabel}</strong></span>
                  <span className={`px-3 py-1 rounded-full font-bold ${sentimentRes.label === 'Positive' ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'}`}>
                    {sentimentRes.label} ({Math.round(sentimentRes.positiveProbability * 100)}%)
                  </span>
                </div>
                <div className="h-40">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={sentimentRes.tokens.map((tok, i) => ({
                        token: tok,
                        hiddenNorm: sentimentRes.hiddenStateNorms[i] ?? 0,
                      }))}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.2)" />
                      <XAxis dataKey="token" stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#94a3b8" tick={{ fontSize: 11 }} />
                      <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', fontSize: 11 }} />
                      <Bar dataKey="hiddenNorm" name="||h_t|| Hidden State Magnitude" fill="#22d3ee" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Speech & Audio Sequences */}
        {app.interactiveMode === 'speech' && (
          <div className="space-y-3 text-xs">
            <div className="flex gap-2">
              {([
                { id: 'vowel', label: 'Steady Vowel Formants' },
                { id: 'chirp', label: 'Rising Pitch Chirp' },
                { id: 'percussion', label: 'Percussive Transient Bursts' },
              ] as const).map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => setAudioPattern(p.id)}
                  className={`px-3 py-1.5 rounded-lg border font-semibold ${
                    audioPattern === p.id
                      ? 'bg-[var(--accent-cyan)] text-slate-950 border-transparent'
                      : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)]'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <div className="lab-elevated p-3">
              <div className="text-[11px] text-[var(--text-muted)] mb-2">
                Mel-Spectrogram Feature Frames (8 Frequency Bins × 16 Time Frames → Fed sequentially to BiLSTM)
              </div>
              <div className="space-y-1">
                {spectrogramGrid.map((row, r) => (
                  <div key={r} className="grid grid-cols-16 gap-1">
                    {row.map((val, c) => (
                      <div
                        key={c}
                        className="h-4 rounded-xs"
                        style={{
                          backgroundColor: `rgba(34, 211, 238, ${Math.max(0.08, val)})`,
                        }}
                        title={`FreqBin ${7 - r}, Frame ${c + 1}: energy=${val}`}
                      />
                    ))}
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </section>

      {/* Complete 12-Section Educational Specification */}
      <section className="lab-card p-5 grid grid-cols-1 md:grid-cols-2 gap-4 text-xs leading-relaxed">
        {[
          { k: '1. Problem Statement', v: app.problemStatement },
          { k: '2. Dataset', v: app.datasetDescription },
          { k: '3. Data Preprocessing', v: app.dataPreprocessing },
          { k: '4. Architecture', v: app.architecture },
          { k: '5. Mathematics', v: app.mathematics },
          { k: '6. Implementation', v: app.implementationNotes },
          { k: '7. Training', v: app.trainingNotes },
          { k: '8. Predictions', v: app.predictionBehavior },
          { k: '9. Evaluation', v: app.evaluationMetrics },
          { k: '10. Limitations & Ethics', v: app.limitations },
          { k: '11. Practical Exercise', v: app.exercise },
        ].map((item) => (
          <div key={item.k} className="lab-elevated p-3.5 space-y-1">
            <div className="font-bold text-[var(--accent-cyan)]">{item.k}</div>
            <p className="m-0 text-[var(--text-secondary)]">{item.v}</p>
          </div>
        ))}
        <div className="md:col-span-2 lab-elevated p-3.5 space-y-1.5">
          <div className="font-bold text-[var(--accent-cyan)]">12. Complete Sample Code</div>
          <pre className="p-3 rounded-lg bg-[#060b18] text-slate-200 font-mono text-xs overflow-x-auto m-0">
            {app.sampleCode}
          </pre>
        </div>
      </section>
    </div>
  );
};
