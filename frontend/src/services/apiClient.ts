const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, '') || '/api';

export interface BackendHealth {
  online: boolean;
  engines?: {
    numpy: string;
    pandas: string;
    sklearn: string;
    torch: string;
  };
  storage?: string;
  sandbox?: string;
}

export async function fetchBackendHealth(): Promise<BackendHealth> {
  try {
    const res = await fetch(`${API_BASE}/health`, { signal: AbortSignal.timeout(5000) });
    if (!res.ok) return { online: false };
    const data = await res.json();
    return { online: true, ...data };
  } catch {
    return { online: false };
  }
}

export async function runBackendTraining(payload: {
  dataset: 'sine_wave' | 'temperature' | 'energy' | 'stock_synthetic' | 'custom';
  customSeries?: number[];
  sequenceLength: number;
  hiddenUnits: number;
  numLayers: number;
  epochs: number;
  batchSize: number;
  learningRate: number;
  dropout: number;
  optimizer: 'adam' | 'sgd' | 'rmsprop';
  lossFn: 'mse' | 'mae';
  architecture: 'lstm' | 'gru' | 'rnn' | 'stacked_lstm' | 'bilstm';
}) {
  const res = await fetch(`${API_BASE}/train`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Training failed' }));
    throw new Error(err.detail || 'Training failed');
  }
  return res.json();
}

export async function executePythonSandbox(code: string): Promise<{
  success: boolean;
  stdout: string;
  stderr: string;
  exitCode: number;
  sandboxed: boolean;
}> {
  const res = await fetch(`${API_BASE}/sandbox/execute`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ code }),
  });
  if (!res.ok) {
    throw new Error('Sandbox service unavailable');
  }
  return res.json();
}

export async function analyzeSentimentBackend(sentence: string) {
  const res = await fetch(`${API_BASE}/train/sentiment`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ sentence }),
  });
  if (!res.ok) throw new Error('Sentiment endpoint unavailable');
  return res.json();
}

export async function generateTextBackend(corpus: string, seedText: string, generateLen = 40) {
  const res = await fetch(`${API_BASE}/train/textgen`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ corpus, seedText, generateLen }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: 'Text generation failed' }));
    throw new Error(err.detail || 'Text generation failed');
  }
  return res.json();
}

export async function syncStateToBackend(userId: string, state: unknown): Promise<void> {
  try {
    await fetch(`${API_BASE}/state/${encodeURIComponent(userId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ state }),
    });
  } catch {
    // Offline fallback uses localStorage silently
  }
}

export async function loadStateFromBackend(userId: string): Promise<unknown | null> {
  try {
    const res = await fetch(`${API_BASE}/state/${encodeURIComponent(userId)}`, {
      signal: AbortSignal.timeout(1500),
    });
    if (!res.ok) return null;
    const data = await res.json();
    return data.state ?? null;
  } catch {
    return null;
  }
}
