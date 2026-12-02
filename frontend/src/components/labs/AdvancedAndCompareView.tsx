import React, { useState } from 'react';
import { KaTeXBlock } from '../common/KaTeXBlock';

interface AdvancedTopic {
  num: number;
  title: string;
  summary: string;
  diagramFlow: string;
  formula: string;
  keyTip: string;
}

const ADVANCED_TOPICS: AdvancedTopic[] = [
  { num: 1, title: 'Stacked LSTM', summary: 'Multiple LSTM layers stacked vertically so lower layers learn local transitions and upper layers capture slower abstract hierarchy.', diagramFlow: 'x_t → [LSTM L1] → h_t^(1) → [LSTM L2] → h_t^(2)', formula: 'h_t^{(l)} = \\text{LSTM}^{(l)}(h_t^{(l-1)}, h_{t-1}^{(l)}, C_{t-1}^{(l)})', keyTip: 'Apply dropout between vertical layers, not on the horizontal cell state.' },
  { num: 2, title: 'Bidirectional LSTM (BiLSTM)', summary: 'Runs one LSTM forward (1→T) and an independent LSTM backward (T→1), concatenating [h_t^→; h_t^←] at every step.', diagramFlow: 'x_t → [→ LSTM] + [← LSTM] → [h_t^→; h_t^←]', formula: 'h_t^{\\text{bi}} = [\\overrightarrow{h_t}; \\overleftarrow{h_t}] \\in \\mathbb{R}^{2H}', keyTip: 'Requires full sequence upfront; ideal for offline NLP/DNA, invalid for causal real-time future forecasting.' },
  { num: 3, title: 'Stateful LSTM', summary: 'Carries final states (h_T, C_T) from batch k directly into (h_0, C_0) of batch k+1 for ultra-long continuous streams.', diagramFlow: 'Chunk 1 (h_T, C_T) ──carry──▶ Chunk 2 (h_0, C_0)', formula: '(h_0^{(k+1)}, C_0^{(k+1)}) \\leftarrow (h_T^{(k)}, C_T^{(k)})', keyTip: 'Must preserve exact sample order across batches and reset states at stream boundaries.' },
  { num: 4, title: 'Stateless LSTM', summary: 'Resets (h_0, C_0) = (0, 0) at the start of every independent mini-batch window—the standard PyTorch/Keras default.', diagramFlow: 'Batch k: (0, 0) → LSTM → pred (reset next batch)', formula: '(h_0, C_0) = (0, 0) \\;\\forall \\text{ mini-batches}', keyTip: 'Allows shuffling training windows freely without leaking cross-batch sequence boundaries.' },
  { num: 5, title: 'Many-to-One Architecture', summary: 'Consumes T steps and reads out a single prediction from the final state h_T.', diagramFlow: '(x₁, x₂, ..., x_T) → h_T → Dense → ŷ', formula: '\\hat{y} = \\phi(W_y h_T + b_y)', keyTip: 'Standard for sentiment classification and single-step forecasting.' },
  { num: 6, title: 'One-to-Many Architecture', summary: 'Takes a single conditioning vector (e.g., image feature or seed) and unrolls step-by-step to generate a sequence.', diagramFlow: 'x₀ → h₁→y₁ → h₂→y₂ → ... → h_T→y_T', formula: 'y_t = g(h_t), \\; x_{t+1} = y_t', keyTip: 'Used in image captioning and music/sequence synthesis.' },
  { num: 7, title: 'Many-to-Many Architecture', summary: 'Produces an output y_t at every time step t (synced tagging) or after encoding (seq2seq).', diagramFlow: 'x₁→h₁→y₁, x₂→h₂→y₂, ..., x_T→h_T→y_T', formula: '\\hat{y}_t = W_y h_t + b_y \\;\\forall t=1\\dots T', keyTip: 'Used for named-entity recognition, POS tagging, and multi-step frame labeling.' },
  { num: 8, title: 'Encoder-Decoder LSTM', summary: 'An Encoder LSTM compresses source sequence into final (h_T, C_T), initializing a Decoder LSTM that generates the target sequence.', diagramFlow: 'Encoder(x₁..x_T) → (h_T, C_T) → Decoder(y₁..y_M)', formula: '(h_0^{\\text{dec}}, C_0^{\\text{dec}}) = (h_T^{\\text{enc}}, C_T^{\\text{enc}})', keyTip: 'Handles different input and output sequence lengths T ≠ M.' },
  { num: 9, title: 'Sequence-to-Sequence (Seq2Seq)', summary: 'Trained end-to-end with teacher forcing during training and autoregressive beam/greedy decoding at inference.', diagramFlow: '<BOS>, y₁..y_(M-1) → Decoder LSTM → y₁..y_M, <EOS>', formula: 'P(Y|X) = \\prod_{t=1}^M P(y_t \\mid y_{<t}, X)', keyTip: 'Teacher forcing stabilizes training; scheduled sampling mitigates exposure bias.' },
  { num: 10, title: 'Attention Mechanisms', summary: 'Computes dynamic alignment weights α_(t,s) over all encoder states h_s^enc so the decoder avoids the fixed-vector bottleneck.', diagramFlow: 'h_t^dec + all h_s^enc → Softmax(α) → Context c_t', formula: 'c_t = \\sum_{s=1}^T \\alpha_{t,s} h_s^{\\text{enc}}', keyTip: 'Directly inspired Transformer multi-head self-attention.' },
  { num: 11, title: 'LSTM with Embeddings', summary: 'Maps sparse discrete token IDs into dense trainable vectors E[token_id] before entering the LSTM.', diagramFlow: 'Token ID → Embedding(V, d) → x_t ∈ R^d → LSTM', formula: 'x_t = E \\cdot \\text{one\\_hot}(w_t)', keyTip: 'Keep padding_idx=0 so padded positions remain neutral.' },
  { num: 12, title: 'LSTM Regularization', summary: 'Combines inter-layer dropout, weight decay (L2), recurrent variational dropout, and early stopping.', diagramFlow: 'LSTM L1 → Dropout(p) → LSTM L2 + Weight Decay', formula: '\\mathcal{L}_{\\text{reg}} = \\mathcal{L} + \\lambda \\|\\theta\\|_2^2', keyTip: 'Never drop the horizontal cell state C_t directly.' },
  { num: 13, title: 'Hyperparameter Optimization', summary: 'Systematically tunes sequence length T, hidden size H, layers, learning rate, dropout, and gradient clip threshold.', diagramFlow: 'Search (T, H, lr, dropout) → Validate Chronologically', formula: '\\theta^* = \\arg\\min_{\\lambda} \\mathcal{L}_{\\text{val}}(\\mathcal{M}(\\lambda))', keyTip: 'Always tune on chronological validation splits, never on the test set.' },
  { num: 14, title: 'Model Deployment', summary: 'Exports trained LSTMs via TorchScript, ONNX Runtime, or TFLite for low-latency streaming inference.', diagramFlow: 'PyTorch Model → ONNX / TorchScript → Edge / API', formula: 'O(H) \\text{ state memory per streaming tick}', keyTip: 'Remember to save and deploy the exact training scaler parameters alongside model weights!' },
  { num: 15, title: 'Model Compression', summary: 'Reduces footprint via dynamic INT8 quantization, weight pruning, and knowledge distillation to smaller student LSTMs.', diagramFlow: 'FP32 LSTM → INT8 Quantized / Pruned LSTM (4× smaller)', formula: 'W_{\\text{int8}} = \\text{round}(W / s)', keyTip: 'Dynamic quantization of nn.LSTM linear projections yields strong CPU speedups with minimal loss.' },
  { num: 16, title: 'LSTM Performance Optimization', summary: 'Maximizes throughput using fused cuDNN kernels, pack_padded_sequence for variable lengths, and mixed precision.', diagramFlow: 'Unpacked Pad → pack_padded_sequence → Fused LSTM Kernel', formula: '\\text{Fused } W_{\\text{all}} = [W_f; W_i; W_C; W_o]', keyTip: 'Packing padded sequences skips wasted computation on <pad> tokens.' },
  { num: 17, title: 'Hybrid Architectures (CNN-LSTM)', summary: 'Uses 1D/2D CNN layers first to extract local spatial/motif features, then LSTM to model long-range temporal evolution.', diagramFlow: 'Raw Signal/Frames → Conv1D/2D → LSTM → Dense', formula: 'z_t = \\text{CNN}(x_t), \\; h_t = \\text{LSTM}(z_t, h_{t-1})', keyTip: 'Excels on video action recognition, ECG waveforms, and spectrograms.' },
  { num: 18, title: 'LSTM Research & Modern Context', summary: 'Modern variants like xLSTM (exponential gating + matrix memory) revisit recurrent architectures for linear-time sequence modeling.', diagramFlow: '1997 CEC → 1999 Forget Gate → Modern Recurrent/SSM Hybrids', formula: 'O(T) \\text{ linear sequence scaling}', keyTip: 'Gating principles from LSTM underpin modern GRUs, xLSTM, and gated state-space models.' },
];

type ArchKey = 'Feedforward NN' | 'Simple RNN' | 'LSTM' | 'GRU' | 'Transformer';

const ARCH_COMPARE: Record<
  ArchKey,
  {
    structure: string;
    memory: string;
    sequential: string;
    longRange: string;
    compute: string;
    training: string;
    parallelization: string;
    advantages: string;
    limitations: string;
    useCases: string;
  }
> = {
  'Feedforward NN': {
    structure: 'Stacked linear layers + nonlinear activations (MLP); no feedback loops.',
    memory: 'None across calls; fixed input window only.',
    sequential: 'Processes fixed-size input vectors independently.',
    longRange: 'Limited strictly to explicit window width.',
    compute: 'O(L · H^2) per fixed vector.',
    training: 'Fast, stable standard backpropagation.',
    parallelization: '100% parallel across samples and features.',
    advantages: 'Simple, fast, low parameter overhead on tabular data.',
    limitations: 'Cannot natively handle variable-length sequences or shared temporal state.',
    useCases: 'Tabular classification/regression, fixed feature vectors.',
  },
  'Simple RNN': {
    structure: 'Single recurrent tanh cell looping h_(t-1) back with shared weights.',
    memory: 'Single coupled hidden state h_t overwritten every step.',
    sequential: 'Step-by-step O(T) recurrence.',
    longRange: 'Poor (~5–10 steps) due to vanishing gradients.',
    compute: 'O(T · H · (H + D)) — lightweight.',
    training: 'Prone to vanishing/exploding gradients via BPTT.',
    parallelization: 'Parallel across batch, sequential across time T.',
    advantages: 'Smallest parameter count (1×) among recurrent cells.',
    limitations: 'Fails long-term dependencies and noisy distractors.',
    useCases: 'Very short sequences, baseline teaching benchmarks.',
  },
  LSTM: {
    structure: '4 neural transforms (Forget, Input, Candidate, Output) + additive Cell State.',
    memory: 'Dual state: long-term linear Cell State C_t + filtered Hidden State h_t.',
    sequential: 'Step-by-step O(T) recurrence; O(1) streaming inference state.',
    longRange: 'Strong (50–200+ steps) via Constant Error Carousel.',
    compute: '4× Simple RNN per step.',
    training: 'Stable with Adam + gradient clipping; slower across very long T.',
    parallelization: 'Parallel across batch, sequential across time T.',
    advantages: 'Handles noise selectively, constant streaming memory, strong on small/medium time series.',
    limitations: 'Cannot parallelize across time steps during training; 4× parameters.',
    useCases: 'Time-series forecasting, edge/streaming telemetry, speech/sensor classification.',
  },
  GRU: {
    structure: '2 gates (Update z_t, Reset r_t) + candidate h_tilde; merges C_t and h_t.',
    memory: 'Single gated hidden state h_t.',
    sequential: 'Step-by-step O(T) recurrence.',
    longRange: 'Strong (comparable to LSTM on many tasks).',
    compute: '3× Simple RNN (~25% fewer params than LSTM).',
    training: 'Often converges slightly faster per epoch on modest datasets.',
    parallelization: 'Parallel across batch, sequential across time T.',
    advantages: 'Fewer parameters and simpler wiring than LSTM.',
    limitations: 'Lacks separate unmasked C_t memory register; still sequential across time.',
    useCases: 'Resource-constrained sequence modeling, rapid recurrent prototyping.',
  },
  Transformer: {
    structure: 'Multi-head self-attention + feedforward blocks + positional encodings.',
    memory: 'Direct pairwise key-value lookup across all tokens in context window.',
    sequential: 'Non-recurrent during training; autoregressive KV-cache at generation.',
    longRange: 'O(1) path length between any two tokens inside context window.',
    compute: 'O(T^2 · d) quadratic attention complexity in sequence length T.',
    training: 'Highly parallelizable across all tokens T on GPUs/TPUs.',
    parallelization: 'Full time-parallelism during training.',
    advantages: 'Dominates massive-scale NLP, multimodal pretraining, and long context lookup.',
    limitations: 'Quadratic O(T^2) memory/compute; can overfit small time-series without strong inductive bias.',
    useCases: 'Large language models, translation, large-scale sequence pretraining.',
  },
};

export const AdvancedAndCompareView: React.FC = () => {
  const [tab, setTab] = useState<'advanced' | 'compare'>('advanced');
  const [selTopic, setSelTopic] = useState(0);
  const [archA, setArchA] = useState<ArchKey>('LSTM');
  const [archB, setArchB] = useState<ArchKey>('Transformer');

  const topic = ADVANCED_TOPICS[selTopic];
  const criteria: Array<{ key: keyof (typeof ARCH_COMPARE)['LSTM']; label: string }> = [
    { key: 'structure', label: 'Internal Structure' },
    { key: 'memory', label: 'Memory Mechanism' },
    { key: 'sequential', label: 'Sequential Processing' },
    { key: 'longRange', label: 'Long-Range Dependencies' },
    { key: 'compute', label: 'Computational Requirements' },
    { key: 'training', label: 'Training Characteristics' },
    { key: 'parallelization', label: 'Parallelization' },
    { key: 'advantages', label: 'Advantages' },
    { key: 'limitations', label: 'Limitations' },
    { key: 'useCases', label: 'Typical Use Cases' },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Advanced LSTM & Comparative Architecture Lab</h1>
          <p className="text-sm text-[var(--text-secondary)]">
            Master all 18 advanced recurrent topologies and compare Feedforward, RNN, LSTM, GRU, and Transformer side-by-side.
          </p>
        </div>
        <div className="flex gap-1.5" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'advanced'}
            onClick={() => setTab('advanced')}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold ${
              tab === 'advanced' ? 'bg-[var(--accent-blue)] text-white' : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
            }`}
          >
            18 Advanced LSTM Topics
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === 'compare'}
            onClick={() => setTab('compare')}
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold ${
              tab === 'compare' ? 'bg-[var(--accent-cyan)] text-slate-950' : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
            }`}
          >
            Comparative Architecture Lab
          </button>
        </div>
      </div>

      {tab === 'advanced' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className="lg:col-span-4 lab-card p-3 max-h-[540px] overflow-y-auto space-y-1">
            {ADVANCED_TOPICS.map((t, i) => (
              <button
                key={t.num}
                type="button"
                onClick={() => setSelTopic(i)}
                className={`w-full text-left px-3 py-2 rounded-lg text-xs font-medium ${
                  selTopic === i
                    ? 'bg-[var(--accent-blue)] text-white'
                    : 'hover:bg-[var(--bg-elevated)] text-[var(--text-secondary)]'
                }`}
              >
                {t.num}. {t.title}
              </button>
            ))}
          </div>

          <div className="lg:col-span-8 lab-card p-5 space-y-4">
            <div className="text-xs font-bold uppercase text-[var(--accent-cyan)]">Advanced Topic {topic.num} of 18</div>
            <h2 className="text-xl font-bold">{topic.title}</h2>
            <p className="text-sm text-[var(--text-secondary)]">{topic.summary}</p>

            <div className="lab-elevated p-4 space-y-2">
              <div className="text-xs font-bold uppercase text-[var(--text-muted)]">Information Flow Topology</div>
              <div className="p-3 rounded-lg bg-[#060b18] border border-[var(--accent-cyan)]/40 font-mono text-xs sm:text-sm text-[var(--accent-cyan)]">
                {topic.diagramFlow}
              </div>
            </div>

            <div className="p-3 rounded-lg bg-[var(--bg-canvas)] border border-[var(--border-subtle)]">
              <KaTeXBlock latex={topic.formula} displayMode />
            </div>

            <div className="p-3.5 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-xs text-emerald-200">
              <strong>Engineering Best Practice:</strong> {topic.keyTip}
            </div>
          </div>
        </div>
      )}

      {tab === 'compare' && (
        <div className="space-y-4">
          <div className="lab-card p-4 flex flex-wrap items-center gap-4 text-xs">
            <div>
              <label htmlFor="cmp-a" className="font-semibold mr-2">Architecture A:</label>
              <select
                id="cmp-a"
                value={archA}
                onChange={(e) => setArchA(e.target.value as ArchKey)}
                className="px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
              >
                {(Object.keys(ARCH_COMPARE) as ArchKey[]).map((k) => (
                  <option key={k} value={k}>{k}</option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="cmp-b" className="font-semibold mr-2">Architecture B:</label>
              <select
                id="cmp-b"
                value={archB}
                onChange={(e) => setArchB(e.target.value as ArchKey)}
                className="px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
              >
                {(Object.keys(ARCH_COMPARE) as ArchKey[]).map((k) => (
                  <option key={k} value={k}>{k}</option>
                ))}
              </select>
            </div>
            <span className="text-[var(--text-muted)]">
              Note: No single architecture is universally superior—each trades off parallelizability, inductive bias, and memory.
            </span>
          </div>

          <div className="lab-card p-4 overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-[var(--border-subtle)]">
                  <th scope="col" className="py-2.5 pr-4 text-[var(--text-muted)] w-48">Dimension</th>
                  <th scope="col" className="py-2.5 pr-4 text-[var(--accent-cyan)] text-sm">{archA}</th>
                  <th scope="col" className="py-2.5 text-[var(--accent-violet)] text-sm">{archB}</th>
                </tr>
              </thead>
              <tbody>
                {criteria.map((c) => (
                  <tr key={c.key} className="border-b border-[var(--border-subtle)]/40">
                    <th scope="row" className="py-2.5 pr-4 font-semibold text-[var(--text-primary)]">{c.label}</th>
                    <td className="py-2.5 pr-4 text-[var(--text-secondary)]">{ARCH_COMPARE[archA][c.key]}</td>
                    <td className="py-2.5 text-[var(--text-secondary)]">{ARCH_COMPARE[archB][c.key]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
