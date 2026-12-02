import React, { useState } from 'react';
import { Check, Copy, Download, Loader2, Play, RotateCcw, ShieldCheck } from 'lucide-react';
import { useLab } from '../../context/LabContext';
import { PYTHON_CURRICULUM } from '../../data/applicationsAndProjectsData';
import { executePythonSandbox } from '../../services/apiClient';

export const CodingLabView: React.FC = () => {
  const { backendHealth } = useLab();
  const [topicIdx, setTopicIdx] = useState(10); // Default to PyTorch LSTM lesson 11
  const [mode, setMode] = useState<'guided' | 'practice' | 'complete'>('complete');

  const topic = PYTHON_CURRICULUM[topicIdx];
  const [guidedVisibleLines, setGuidedVisibleLines] = useState(topic.guidedSteps.length);
  const [code, setCode] = useState(topic.solutionCode);
  const [copied, setCopied] = useState(false);

  const [running, setRunning] = useState(false);
  const [execResult, setExecResult] = useState<{
    executed: boolean;
    success: boolean;
    stdout: string;
    stderr: string;
  } | null>(null);

  const selectTopic = (idx: number, nextMode = mode) => {
    const t = PYTHON_CURRICULUM[idx];
    setTopicIdx(idx);
    setExecResult(null);
    if (nextMode === 'guided') {
      setGuidedVisibleLines(1);
      setCode(t.guidedSteps.map((s) => s.line).join('\n'));
    } else if (nextMode === 'practice') {
      setCode(t.starterCode);
    } else {
      setCode(t.solutionCode);
    }
  };

  const handleModeChange = (nextMode: 'guided' | 'practice' | 'complete') => {
    setMode(nextMode);
    selectTopic(topicIdx, nextMode);
  };

  const handleRun = async () => {
    setRunning(true);
    setExecResult(null);
    const activeCode =
      mode === 'guided'
        ? topic.guidedSteps
            .slice(0, guidedVisibleLines)
            .map((s) => s.line)
            .join('\n')
        : code;

    if (!backendHealth.online) {
      setRunning(false);
      setExecResult({
        executed: false,
        success: false,
        stdout: '',
        stderr:
          'Python Sandbox Backend is offline. Per policy, we never simulate fake execution. Expected output preview:\n' +
          topic.expectedPreviewOutput,
      });
      return;
    }

    try {
      const res = await executePythonSandbox(activeCode);
      setExecResult({
        executed: true,
        success: res.success,
        stdout: res.stdout,
        stderr: res.stderr,
      });
    } catch (e) {
      setExecResult({
        executed: false,
        success: false,
        stdout: '',
        stderr: e instanceof Error ? e.message : 'Execution error',
      });
    } finally {
      setRunning(false);
    }
  };

  const handleDownload = () => {
    const blob = new Blob([code], { type: 'text/x-python' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${topic.id}.py`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const lines = code.split('\n');

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Lab 4: Interactive Python Coding Laboratory</h1>
          <p className="text-sm text-[var(--text-secondary)]">
            18 structured Python, NumPy, Pandas, scikit-learn & PyTorch LSTM lessons executed inside an AST-validated isolated sandbox.
          </p>
        </div>
        <div className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs border border-[var(--border-subtle)] bg-[var(--bg-elevated)]">
          <ShieldCheck className={`w-4 h-4 ${backendHealth.online ? 'text-emerald-400' : 'text-amber-400'}`} />
          <span>
            {backendHealth.online
              ? 'Isolated Python Sandbox Ready (NumPy / Pandas / Sklearn / PyTorch)'
              : 'Sandbox Offline — Start FastAPI Backend for Live Execution'}
          </span>
        </div>
      </div>

      {/* 18-Topic Curriculum Selector */}
      <div className="lab-card p-3 flex gap-1.5 overflow-x-auto">
        {PYTHON_CURRICULUM.map((item, idx) => (
          <button
            key={item.id}
            type="button"
            onClick={() => selectTopic(idx)}
            className={`shrink-0 px-2.5 py-1.5 rounded-lg text-xs font-medium border ${
              topicIdx === idx
                ? 'bg-[var(--accent-blue)] text-white border-transparent'
                : 'bg-[var(--bg-elevated)] border-[var(--border-subtle)] text-[var(--text-secondary)]'
            }`}
          >
            {item.title}
          </button>
        ))}
      </div>

      {/* Mode Switcher + Topic Explanation */}
      <div className="lab-card p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold">{topic.title}</h2>
            <p className="text-xs text-[var(--text-secondary)] m-0">{topic.explanation}</p>
          </div>
          <div className="flex gap-1.5 text-xs">
            {[
              { id: 'guided' as const, label: 'Mode A: Guided' },
              { id: 'practice' as const, label: 'Mode B: Practice' },
              { id: 'complete' as const, label: 'Mode C: Complete' },
            ].map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => handleModeChange(m.id)}
                className={`px-2.5 py-1.5 rounded-lg font-semibold ${
                  mode === m.id
                    ? 'bg-[var(--accent-cyan)] text-slate-950'
                    : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        {mode === 'practice' && (
          <div className="p-3 rounded-lg bg-amber-500/10 border border-amber-500/30 text-xs flex flex-wrap justify-between items-center gap-2">
            <span>
              <strong>Exercise:</strong> {topic.practicePrompt}
            </span>
            <button
              type="button"
              onClick={() => setCode(topic.solutionCode)}
              className="px-2.5 py-1 rounded bg-[var(--bg-surface)] border border-[var(--border-subtle)] font-semibold"
            >
              Load Reference Solution
            </button>
          </div>
        )}
      </div>

      {/* Editor + Output Console */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        <div className="xl:col-span-7 lab-card p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-bold uppercase text-[var(--text-muted)]">
              {mode === 'guided' ? 'Guided Line-by-Line Walkthrough' : 'Python Editor'}
            </span>
            <div className="flex flex-wrap gap-1.5 text-xs">
              <button
                type="button"
                onClick={() => {
                  navigator.clipboard?.writeText(code);
                  setCopied(true);
                  setTimeout(() => setCopied(false), 1200);
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                Copy
              </button>
              <button
                type="button"
                onClick={() => selectTopic(topicIdx)}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Reset
              </button>
              <button
                type="button"
                onClick={handleDownload}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
              >
                <Download className="w-3.5 h-3.5" /> .py
              </button>
              <button
                type="button"
                onClick={handleRun}
                disabled={running}
                className="inline-flex items-center gap-1 px-3 py-1 rounded bg-[var(--accent-green)] text-slate-950 font-bold"
              >
                {running ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5 fill-current" />}
                Run Code
              </button>
            </div>
          </div>

          {mode === 'guided' ? (
            <div className="space-y-2">
              {topic.guidedSteps.slice(0, guidedVisibleLines).map((st, i) => (
                <div key={i} className="p-2.5 rounded-lg bg-[#060b18] border border-[var(--border-subtle)]">
                  <pre className="m-0 text-xs font-mono text-cyan-300 overflow-x-auto">{st.line}</pre>
                  <div className="text-[11px] text-[var(--text-secondary)] mt-1">↳ {st.note}</div>
                </div>
              ))}
              {guidedVisibleLines < topic.guidedSteps.length && (
                <button
                  type="button"
                  onClick={() => setGuidedVisibleLines((v) => v + 1)}
                  className="px-3 py-1.5 rounded-lg bg-[var(--accent-blue)] text-white text-xs font-semibold"
                >
                  Reveal Next Line ({guidedVisibleLines}/{topic.guidedSteps.length})
                </button>
              )}
            </div>
          ) : (
            <div className="flex rounded-xl border border-[var(--border-subtle)] bg-[#060b18] overflow-hidden">
              <div className="py-3 px-2.5 text-right text-[11px] font-mono text-slate-500 select-none bg-[#040812] border-r border-slate-800">
                {lines.map((_, i) => (
                  <div key={i} className="leading-5">
                    {i + 1}
                  </div>
                ))}
              </div>
              <textarea
                aria-label="Python code editor"
                value={code}
                onChange={(e) => setCode(e.target.value)}
                rows={Math.max(10, lines.length + 1)}
                spellCheck={false}
                className="flex-1 p-3 bg-transparent text-slate-100 font-mono text-xs leading-5 resize-y outline-none"
              />
            </div>
          )}
        </div>

        {/* Output Console & Expected Reference */}
        <div className="xl:col-span-5 space-y-4">
          <div className="lab-card p-4 space-y-2">
            <div className="text-xs font-bold uppercase text-[var(--accent-cyan)]">Output Console</div>
            {execResult ? (
              <div className="space-y-2">
                <div className={`text-[11px] font-semibold ${execResult.executed && execResult.success ? 'text-emerald-400' : 'text-amber-400'}`}>
                  {execResult.executed
                    ? execResult.success
                      ? 'Executed Successfully in Isolated Python Sandbox'
                      : 'Execution Returned Error'
                    : 'Not Executed (Backend Offline)'}
                </div>
                {execResult.stdout && (
                  <pre className="p-3 rounded-lg bg-[#060b18] text-emerald-300 text-xs font-mono overflow-x-auto m-0">
                    {execResult.stdout}
                  </pre>
                )}
                {execResult.stderr && (
                  <pre className="p-3 rounded-lg bg-rose-950/30 border border-rose-500/40 text-rose-300 text-xs font-mono overflow-x-auto m-0 whitespace-pre-wrap">
                    {execResult.stderr}
                  </pre>
                )}
              </div>
            ) : (
              <div className="text-xs text-[var(--text-muted)] p-3 rounded-lg bg-[var(--bg-elevated)]">
                Click <strong>Run Code</strong> to execute inside the AST-validated Python subprocess sandbox.
              </div>
            )}
          </div>

          <div className="lab-card p-4 space-y-2 text-xs">
            <div className="font-bold uppercase text-[var(--text-muted)]">Expected Output Reference</div>
            <div className="p-3 rounded-lg bg-[var(--bg-elevated)] font-mono text-[var(--text-secondary)]">
              {topic.expectedPreviewOutput}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
