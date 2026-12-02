import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Eye,
  EyeOff,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  RotateCcw,
  StepBack,
  StepForward,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useLab } from '../../context/LabContext';
import { createPresetLSTM, lstmForwardSequence, lstmStep } from '../../math/lstmEngine';
import { KaTeXBlock } from '../common/KaTeXBlock';
import { LessonModuleView } from '../curriculum/LessonModuleView';

type ArchComponentId =
  | 'x_t'
  | 'h_prev'
  | 'C_prev'
  | 'concat'
  | 'W_f'
  | 'b_f'
  | 'forget_sig'
  | 'mul_f'
  | 'W_i'
  | 'b_i'
  | 'input_sig'
  | 'W_C'
  | 'b_C'
  | 'cand_tanh'
  | 'mul_i'
  | 'add_C'
  | 'C_t'
  | 'W_o'
  | 'b_o'
  | 'output_sig'
  | 'out_tanh'
  | 'mul_o'
  | 'h_t';

interface ComponentSpec {
  id: ArchComponentId;
  name: string;
  stageOrder: number;
  formula: string;
  purpose: string;
  beginnerPurpose: string;
  inputs: string;
  outputs: string;
  dimensions: string;
  analogy: string;
  nextComponent: string;
  mistakes: string;
}

const COMPONENT_SPECS: Record<ArchComponentId, ComponentSpec> = {
  x_t: {
    id: 'x_t',
    name: 'Input Vector (x_t)',
    stageOrder: 1,
    formula: 'x_t \\in \\mathbb{R}^D',
    purpose: 'Delivers the feature observations at current time step t into the cell.',
    beginnerPurpose: 'The brand-new clue arriving right now (e.g., today’s temperature or the current word).',
    inputs: 'External sequence dataset or previous layer output',
    outputs: 'Feeds Concatenation [h_(t-1); x_t]',
    dimensions: '(D,) per sample or (B, D) batched',
    analogy: 'A fresh page arriving on your desk at tick t.',
    nextComponent: 'Concatenation [h_(t-1); x_t]',
    mistakes: 'Feeding unscaled raw values (e.g., 10,000) directly saturates sigmoid/tanh gates.',
  },
  h_prev: {
    id: 'h_prev',
    name: 'Previous Hidden State (h_(t-1))',
    stageOrder: 2,
    formula: 'h_{t-1} \\in (-1, 1)^H',
    purpose: 'Provides short-term working context from step t-1 to help all gates evaluate x_t.',
    beginnerPurpose: 'Your immediate working summary from the previous step.',
    inputs: 'Hidden output of step t-1 (initialized to zeros at t=0)',
    outputs: 'Feeds Concatenation [h_(t-1); x_t]',
    dimensions: '(H,)',
    analogy: 'What you were actively keeping in mind a moment ago.',
    nextComponent: 'Concatenation [h_(t-1); x_t]',
    mistakes: 'Confusing h_(t-1) with long-term memory C_(t-1).',
  },
  C_prev: {
    id: 'C_prev',
    name: 'Previous Cell State (C_(t-1))',
    stageOrder: 3,
    formula: 'C_{t-1} \\in \\mathbb{R}^H',
    purpose: 'Carries accumulated long-term memory straight into step t along the top highway.',
    beginnerPurpose: 'The long-term notebook arriving from earlier steps.',
    inputs: 'Cell state output of step t-1',
    outputs: 'Enters Forget Multiplication (f_t ⊙ C_(t-1))',
    dimensions: '(H,)',
    analogy: 'The conveyor belt carrying saved notes from earlier chapters.',
    nextComponent: 'Forget Multiplication (×)',
    mistakes: 'Assuming C_(t-1) is bounded in [-1, 1]; it is unbounded across accumulation.',
  },
  concat: {
    id: 'concat',
    name: 'Concatenation ([h_(t-1); x_t])',
    stageOrder: 4,
    formula: 'z_t = [h_{t-1}; x_t] \\in \\mathbb{R}^{H+D}',
    purpose: 'Stacks previous hidden context and current input into a single vector z_t shared by all four gate transforms.',
    beginnerPurpose: 'Puts "what I just saw" and "what just arrived" side-by-side so every gate sees both.',
    inputs: 'h_(t-1) and x_t',
    outputs: 'z_t broadcast to W_f, W_i, W_C, W_o',
    dimensions: '(H + D,)',
    analogy: 'Stapling yesterday’s summary and today’s memo onto one clipboard.',
    nextComponent: 'Weight matrices W_f, W_i, W_C, W_o',
    mistakes: 'Adding h_(t-1) + x_t instead of concatenating them end-to-end.',
  },
  W_f: {
    id: 'W_f',
    name: 'Forget Gate Weight Matrix (W_f)',
    stageOrder: 5,
    formula: 'W_f \\in \\mathbb{R}^{H \\times (H+D)}',
    purpose: 'Projects z_t to score which memory coordinates should be kept or erased.',
    beginnerPurpose: 'Sensitivity knobs telling the Forget Gate what cues trigger forgetting.',
    inputs: 'z_t',
    outputs: 'W_f z_t -> Bias addition b_f',
    dimensions: '(H, H + D)',
    analogy: 'Rules deciding when a topic change means clearing old notes.',
    nextComponent: 'Forget Bias (b_f) & Sigmoid (σ)',
    mistakes: 'Initializing weights too large saturates sigmoid early in training.',
  },
  b_f: {
    id: 'b_f',
    name: 'Forget Gate Bias (b_f)',
    stageOrder: 5,
    formula: 'b_f \\in \\mathbb{R}^H',
    purpose: 'Shifts the default retention threshold of the forget gate.',
    beginnerPurpose: 'Default openness of the eraser valve (positive bias = remember by default).',
    inputs: 'Added to W_f z_t',
    outputs: 'a_f = W_f z_t + b_f',
    dimensions: '(H,)',
    analogy: 'A spring holding the retention valve open unless told to close.',
    nextComponent: 'Forget Sigmoid (σ)',
    mistakes: 'Initializing b_f = 0 instead of +1.0 on very long lag tasks can slow early memory learning.',
  },
  forget_sig: {
    id: 'forget_sig',
    name: 'Forget Gate Sigmoid (f_t)',
    stageOrder: 5,
    formula: 'f_t = \\sigma(W_f z_t + b_f) \\in (0, 1)^H',
    purpose: 'Produces continuous retention fractions between 0 (forget) and 1 (keep) for each cell dimension.',
    beginnerPurpose: 'The eraser valve setting: 0.9 means keep 90%, 0.1 means erase 90%.',
    inputs: 'a_f = W_f z_t + b_f',
    outputs: 'f_t -> Forget Multiplication (×)',
    dimensions: '(H,)',
    analogy: 'Dimmer switch controlling how bright old ink remains.',
    nextComponent: 'Forget Multiplication (f_t ⊙ C_(t-1))',
    mistakes: 'Thinking f_t = 0 deletes weights—it only scales the activation C_(t-1) for this sequence.',
  },
  mul_f: {
    id: 'mul_f',
    name: 'Forget Multiplication (⊙)',
    stageOrder: 8,
    formula: 'r_t = f_t \\odot C_{t-1}',
    purpose: 'Element-wise scales previous cell state C_(t-1) by f_t to compute retained memory.',
    beginnerPurpose: 'Applies the eraser percentages directly to every slot of old memory.',
    inputs: 'f_t and C_(t-1)',
    outputs: 'Retained memory -> Cell State Addition (+)',
    dimensions: '(H,)',
    analogy: 'Trimming each memory slot by its keep-percentage.',
    nextComponent: 'Cell State Update (+)',
    mistakes: 'Confusing element-wise Hadamard ⊙ with matrix multiplication.',
  },
  W_i: {
    id: 'W_i',
    name: 'Input Gate Weight Matrix (W_i)',
    stageOrder: 6,
    formula: 'W_i \\in \\mathbb{R}^{H \\times (H+D)}',
    purpose: 'Learns which patterns in z_t deserve writing into long-term memory.',
    beginnerPurpose: 'Detects when incoming clues are important enough to write down.',
    inputs: 'z_t',
    outputs: 'W_i z_t -> b_i',
    dimensions: '(H, H + D)',
    analogy: 'An editor deciding whether an incoming fact is headline-worthy.',
    nextComponent: 'Input Bias (b_i) & Sigmoid (σ)',
    mistakes: 'Conflating Input Gate (how much to write) with Candidate State (what value to write).',
  },
  b_i: {
    id: 'b_i',
    name: 'Input Gate Bias (b_i)',
    stageOrder: 6,
    formula: 'b_i \\in \\mathbb{R}^H',
    purpose: 'Offsets the Input Gate pre-activation.',
    beginnerPurpose: 'Sets the baseline threshold for writing new information.',
    inputs: 'Added to W_i z_t',
    outputs: 'a_i = W_i z_t + b_i',
    dimensions: '(H,)',
    analogy: 'How strict the pen gate is by default.',
    nextComponent: 'Input Sigmoid (σ)',
    mistakes: 'Sharing biases across gates instead of keeping independent b_i.',
  },
  input_sig: {
    id: 'input_sig',
    name: 'Input Gate Sigmoid (i_t)',
    stageOrder: 6,
    formula: 'i_t = \\sigma(W_i z_t + b_i) \\in (0, 1)^H',
    purpose: 'Outputs per-dimension write fractions in (0, 1).',
    beginnerPurpose: 'The pen valve deciding what percentage of the draft note gets saved.',
    inputs: 'a_i = W_i z_t + b_i',
    outputs: 'i_t -> Input Multiplication (×)',
    dimensions: '(H,)',
    analogy: '0% blocks noisy distractors; 100% writes new clues completely.',
    nextComponent: 'Input Multiplication (i_t ⊙ C_tilde)',
    mistakes: 'Assuming i_t must equal 1 - f_t (that coupling is GRU, not standard LSTM!).',
  },
  W_C: {
    id: 'W_C',
    name: 'Candidate Weight Matrix (W_C)',
    stageOrder: 7,
    formula: 'W_C \\in \\mathbb{R}^{H \\times (H+D)}',
    purpose: 'Transforms z_t into raw candidate content proposals.',
    beginnerPurpose: 'Extracts the meaning/value of the new clue before bounding it.',
    inputs: 'z_t',
    outputs: 'W_C z_t -> b_C',
    dimensions: '(H, H + D)',
    analogy: 'Drafting the text of a new note.',
    nextComponent: 'Candidate Bias (b_C) & Tanh',
    mistakes: 'Using sigmoid instead of tanh here would forbid negative updates.',
  },
  b_C: {
    id: 'b_C',
    name: 'Candidate Bias (b_C)',
    stageOrder: 7,
    formula: 'b_C \\in \\mathbb{R}^H',
    purpose: 'Offsets candidate pre-activations before tanh.',
    beginnerPurpose: 'Baseline bias of newly drafted memory proposals.',
    inputs: 'Added to W_C z_t',
    outputs: 'a_C = W_C z_t + b_C',
    dimensions: '(H,)',
    analogy: 'Baseline tint of new notes.',
    nextComponent: 'Candidate Tanh (C_tilde)',
    mistakes: 'Large bias pushes tanh into flat saturation with near-zero derivative.',
  },
  cand_tanh: {
    id: 'cand_tanh',
    name: 'Candidate Cell State (C_tilde)',
    stageOrder: 7,
    formula: '\\tilde{C}_t = \\tanh(W_C z_t + b_C) \\in (-1, 1)^H',
    purpose: 'Generates signed, bounded candidate updates in (-1, 1).',
    beginnerPurpose: 'The proposed new memory note (can be positive or negative).',
    inputs: 'a_C = W_C z_t + b_C',
    outputs: 'C_tilde -> Input Multiplication (×)',
    dimensions: '(H,)',
    analogy: 'A draft sticky note waiting for Input Gate approval.',
    nextComponent: 'Input Multiplication (i_t ⊙ C_tilde)',
    mistakes: 'Thinking C_tilde replaces C_(t-1); it is scaled by i_t and ADDED.',
  },
  mul_i: {
    id: 'mul_i',
    name: 'Input Multiplication (⊙)',
    stageOrder: 9,
    formula: 'a_t^{\\text{add}} = i_t \\odot \\tilde{C}_t',
    purpose: 'Filters candidate proposals through the Input Gate.',
    beginnerPurpose: 'Decides how strongly the new draft note enters memory.',
    inputs: 'i_t and C_tilde',
    outputs: 'Added memory -> Cell State Addition (+)',
    dimensions: '(H,)',
    analogy: 'Adjusting ink opacity before writing onto the permanent log.',
    nextComponent: 'Cell State Update (+)',
    mistakes: 'Forgetting that i_t = 0 completely cancels C_tilde.',
  },
  add_C: {
    id: 'add_C',
    name: 'Cell State Addition (+)',
    stageOrder: 10,
    formula: 'C_t = (f_t \\odot C_{t-1}) + (i_t \\odot \\tilde{C}_t)',
    purpose: 'Combines retained previous memory and gated new memory linearly—the heart of the Constant Error Carousel.',
    beginnerPurpose: 'Merges what we kept from the past with what we learned just now.',
    inputs: 'f_t ⊙ C_(t-1) and i_t ⊙ C_tilde',
    outputs: 'Updated Cell State C_t',
    dimensions: '(H,)',
    analogy: 'Updating a bank balance: (interest × old balance) + new deposit.',
    nextComponent: 'Current Cell State (C_t)',
    mistakes: 'Thinking this addition applies tanh afterward—no, C_t flows onward cleanly!',
  },
  C_t: {
    id: 'C_t',
    name: 'Current Cell State (C_t)',
    stageOrder: 10,
    formula: 'C_t \\in \\mathbb{R}^H',
    purpose: 'Updated long-term memory passed forward to step t+1 and branched vertically toward h_t.',
    beginnerPurpose: 'The freshly updated long-term memory ready for the next step.',
    inputs: 'Cell State Addition (+)',
    outputs: 'Next step C_t AND Output branch tanh(C_t)',
    dimensions: '(H,)',
    analogy: 'The updated conveyor belt moving onto step t+1.',
    nextComponent: 'Output Tanh & Step t+1',
    mistakes: 'Assuming C_t is returned as the layer’s main sequence output tensor (PyTorch `output` returns h_t, while C_t is inside `(h_n, c_n)`).',
  },
  W_o: {
    id: 'W_o',
    name: 'Output Gate Weight Matrix (W_o)',
    stageOrder: 11,
    formula: 'W_o \\in \\mathbb{R}^{H \\times (H+D)}',
    purpose: 'Determines which dimensions of long-term memory are relevant to expose at step t.',
    beginnerPurpose: 'Rules deciding what part of memory is needed right now.',
    inputs: 'z_t',
    outputs: 'W_o z_t -> b_o',
    dimensions: '(H, H + D)',
    analogy: 'Context cues telling the spokesperson what question is being asked.',
    nextComponent: 'Output Bias (b_o) & Sigmoid',
    mistakes: 'Thinking W_o reads C_t directly in standard LSTM (standard LSTM computes o_t from z_t = [h_(t-1); x_t]).',
  },
  b_o: {
    id: 'b_o',
    name: 'Output Gate Bias (b_o)',
    stageOrder: 11,
    formula: 'b_o \\in \\mathbb{R}^H',
    purpose: 'Offsets the Output Gate pre-activation.',
    beginnerPurpose: 'Default openness of the output valve.',
    inputs: 'Added to W_o z_t',
    outputs: 'a_o = W_o z_t + b_o',
    dimensions: '(H,)',
    analogy: 'Default volume knob on the spokesperson mic.',
    nextComponent: 'Output Sigmoid (σ)',
    mistakes: 'Confusing b_o with the final Dense readout bias b_y.',
  },
  output_sig: {
    id: 'output_sig',
    name: 'Output Gate Sigmoid (o_t)',
    stageOrder: 11,
    formula: 'o_t = \\sigma(W_o z_t + b_o) \\in (0, 1)^H',
    purpose: 'Outputs read-filter percentages in (0, 1) for tanh(C_t).',
    beginnerPurpose: 'Valve selecting how much of long-term memory gets revealed in h_t.',
    inputs: 'a_o = W_o z_t + b_o',
    outputs: 'o_t -> Output Multiplication (×)',
    dimensions: '(H,)',
    analogy: 'Spotlight illuminating only relevant memory slots.',
    nextComponent: 'Output Multiplication (o_t ⊙ tanh(C_t))',
    mistakes: 'Believing o_t = 0 erases C_t; C_t remains untouched.',
  },
  out_tanh: {
    id: 'out_tanh',
    name: 'Cell State Output Tanh',
    stageOrder: 12,
    formula: '\\tanh(C_t) \\in (-1, 1)^H',
    purpose: 'Squashes unbounded C_t into (-1, 1) before gating into h_t.',
    beginnerPurpose: 'Normalizes memory values neatly between -1 and +1 before speaking.',
    inputs: 'C_t',
    outputs: 'tanh(C_t) -> Output Multiplication (×)',
    dimensions: '(H,)',
    analogy: 'Translating raw notebook numbers into a standardized -1..+1 scale.',
    nextComponent: 'Output Multiplication (×)',
    mistakes: 'Thinking this tanh modifies C_t itself—it only transforms the vertical branch out to h_t.',
  },
  mul_o: {
    id: 'mul_o',
    name: 'Output Multiplication (⊙)',
    stageOrder: 12,
    formula: 'h_t = o_t \\odot \\tanh(C_t)',
    purpose: 'Multiplies filtered gate o_t with normalized memory tanh(C_t).',
    beginnerPurpose: 'Produces the final exposed working output vector h_t.',
    inputs: 'o_t and tanh(C_t)',
    outputs: 'Current Hidden State h_t',
    dimensions: '(H,)',
    analogy: 'Speaking only the spotlighted parts of your normalized memory.',
    nextComponent: 'Current Hidden State (h_t)',
    mistakes: 'Omitting tanh(C_t) can destabilize h_t if C_t accumulated large values.',
  },
  h_t: {
    id: 'h_t',
    name: 'Current Hidden State (h_t)',
    stageOrder: 12,
    formula: 'h_t \\in (-1, 1)^H',
    purpose: 'Exposed cell output sent upward to predictions/next layers AND forward to step t+1.',
    beginnerPurpose: 'Today’s final working answer and context for tomorrow.',
    inputs: 'Output Multiplication (×)',
    outputs: 'Next step h_t AND optional readout y_t / upper layer',
    dimensions: '(H,)',
    analogy: 'Your spoken summary plus the working note carried to the next tick.',
    nextComponent: 'Step t+1 / Readout Head',
    mistakes: 'Assuming h_t contains the entire unmasked C_t.',
  },
};

export const LSTMArchitectureView: React.FC = () => {
  const { animationSpeed, reduceMotion } = useLab();
  const [viewTab, setViewTab] = useState<'single' | 'unrolled' | 'lessons'>('single');
  const [selectedId, setSelectedId] = useState<ArchComponentId>('forget_sig');
  const [hoveredId, setHoveredId] = useState<ArchComponentId | null>(null);
  const [stage, setStage] = useState<number>(12);
  const [autoPlay, setAutoPlay] = useState(false);
  const [zoom, setZoom] = useState(1);
  const [showFormulas, setShowFormulas] = useState(true);
  const [showValues, setShowValues] = useState(true);
  const [explainMode, setExplainMode] = useState<'beginner' | 'technical'>('technical');
  const [isFullscreen, setIsFullscreen] = useState(false);

  // Unrolled 5-step state
  const [selectedStep, setSelectedStep] = useState(2);

  const containerRef = useRef<HTMLDivElement>(null);

  const preset = useMemo(() => createPresetLSTM(1, 1), []);
  const trace = useMemo(() => lstmStep(preset), [preset]);
  const unrolledTraces = useMemo(
    () =>
      lstmForwardSequence(
        [[0.8], [0.2], [-0.5], [0.9], [0.4]],
        preset.weights,
        [0.4],
        [0.6]
      ),
    [preset]
  );

  useEffect(() => {
    if (!autoPlay) return;
    const ms = animationSpeed === 'slow' ? 1400 : animationSpeed === 'fast' ? 450 : 850;
    const id = window.setInterval(() => {
      setStage((s) => (s >= 12 ? 1 : s + 1));
    }, ms);
    return () => window.clearInterval(id);
  }, [autoPlay, animationSpeed]);

  const toggleFullscreen = () => {
    if (!document.fullscreenElement && containerRef.current) {
      containerRef.current.requestFullscreen?.().then(() => setIsFullscreen(true)).catch(() => {});
    } else if (document.fullscreenElement) {
      document.exitFullscreen?.().then(() => setIsFullscreen(false)).catch(() => {});
    }
  };

  const liveValueMap: Record<ArchComponentId, string> = {
    x_t: trace.x_t[0].toFixed(2),
    h_prev: trace.h_prev[0].toFixed(2),
    C_prev: trace.C_prev[0].toFixed(2),
    concat: `[${trace.z_t.map((v) => v.toFixed(2)).join(', ')}]`,
    W_f: `[${preset.weights.forget.W[0].join(', ')}]`,
    b_f: preset.weights.forget.b[0].toFixed(2),
    forget_sig: `f=${trace.f_t[0].toFixed(4)}`,
    mul_f: trace.retainedMemory[0].toFixed(4),
    W_i: `[${preset.weights.input.W[0].join(', ')}]`,
    b_i: preset.weights.input.b[0].toFixed(2),
    input_sig: `i=${trace.i_t[0].toFixed(4)}`,
    W_C: `[${preset.weights.candidate.W[0].join(', ')}]`,
    b_C: preset.weights.candidate.b[0].toFixed(2),
    cand_tanh: `C̃=${trace.C_tilde[0].toFixed(4)}`,
    mul_i: trace.addedMemory[0].toFixed(4),
    add_C: trace.C_t[0].toFixed(4),
    C_t: `C=${trace.C_t[0].toFixed(4)}`,
    W_o: `[${preset.weights.output.W[0].join(', ')}]`,
    b_o: preset.weights.output.b[0].toFixed(2),
    output_sig: `o=${trace.o_t[0].toFixed(4)}`,
    out_tanh: trace.tanhC[0].toFixed(4),
    mul_o: trace.h_t[0].toFixed(4),
    h_t: `h=${trace.h_t[0].toFixed(4)}`,
  };

  const activeSpec = COMPONENT_SPECS[selectedId];
  const hoverSpec = hoveredId ? COMPONENT_SPECS[hoveredId] : null;

  const boxStyle = (id: ArchComponentId, baseFill: string, strokeCol: string) => {
    const spec = COMPONENT_SPECS[id];
    const isSel = selectedId === id;
    const isActive = spec.stageOrder <= stage;
    return {
      fill: baseFill,
      stroke: isSel ? '#22d3ee' : strokeCol,
      strokeWidth: isSel ? 3 : 1.7,
      opacity: isActive ? 1 : 0.32,
      cursor: 'pointer',
    };
  };

  return (
    <div ref={containerRef} className="space-y-5 bg-[var(--bg-canvas)]">
      {/* Header + Sub-View Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Complete LSTM Architecture Explorer</h1>
          <p className="text-xs sm:text-sm text-[var(--text-secondary)]">
            Click or hover any of the 17+ interactive components to inspect formulas, tensor dimensions, and real calculated values.
          </p>
        </div>

        <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Architecture Views">
          {[
            { id: 'single' as const, label: 'Single Cell Diagram' },
            { id: 'unrolled' as const, label: 'Unrolled 5-Step LSTM' },
            { id: 'lessons' as const, label: 'Module 4 Lessons (4)' },
          ].map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={viewTab === t.id}
              onClick={() => setViewTab(t.id)}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold ${
                viewTab === t.id
                  ? 'bg-[var(--accent-blue)] text-white'
                  : 'bg-[var(--bg-elevated)] border border-[var(--border-subtle)]'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {viewTab === 'lessons' && <LessonModuleView moduleId="architecture" />}

      {viewTab === 'single' && (
        <>
          {/* Controls Toolbar */}
          <div className="lab-card p-3 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => setAutoPlay(!autoPlay)}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg bg-[var(--accent-blue)] text-white font-semibold"
              >
                {autoPlay ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                <span>{autoPlay ? 'Pause' : 'Auto-Play'}</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setAutoPlay(false);
                  setStage((s) => Math.max(1, s - 1));
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
                aria-label="Previous operation"
              >
                <StepBack className="w-3.5 h-3.5" /> Prev
              </button>
              <button
                type="button"
                onClick={() => {
                  setAutoPlay(false);
                  setStage((s) => Math.min(12, s + 1));
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
                aria-label="Next operation"
              >
                Next <StepForward className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => {
                  setAutoPlay(false);
                  setStage(12);
                }}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Reset (Full)
              </button>
              <span className="px-2 font-mono text-[var(--accent-cyan)]">Stage {stage}/12</span>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(0.7, Number((z - 0.15).toFixed(2))))}
                className="p-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
                aria-label="Zoom out"
              >
                <ZoomOut className="w-3.5 h-3.5" />
              </button>
              <span className="font-mono text-[11px]">{Math.round(zoom * 100)}%</span>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(1.6, Number((z + 0.15).toFixed(2))))}
                className="p-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
                aria-label="Zoom in"
              >
                <ZoomIn className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setShowFormulas(!showFormulas)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
              >
                {showFormulas ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                <span>Formulas</span>
              </button>
              <button
                type="button"
                onClick={() => setShowValues(!showValues)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
              >
                {showValues ? <Eye className="w-3.5 h-3.5" /> : <EyeOff className="w-3.5 h-3.5" />}
                <span>Values</span>
              </button>
              <button
                type="button"
                onClick={() => setExplainMode(explainMode === 'beginner' ? 'technical' : 'beginner')}
                className="px-2.5 py-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--accent-violet)] text-[var(--accent-violet)] font-semibold capitalize"
              >
                {explainMode} View
              </button>
              <button
                type="button"
                onClick={toggleFullscreen}
                className="p-1.5 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
                aria-label="Toggle fullscreen"
              >
                {isFullscreen ? <Minimize2 className="w-3.5 h-3.5" /> : <Maximize2 className="w-3.5 h-3.5" />}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 xl:grid-cols-3 gap-5">
            {/* Interactive SVG Architecture Canvas */}
            <div className="xl:col-span-2 lab-card p-4 space-y-2">
              {/* Hover Preview Bar */}
              <div className="min-h-[28px] px-3 py-1 rounded-lg bg-[var(--bg-elevated)] text-xs flex items-center justify-between">
                {hoverSpec ? (
                  <span>
                    <strong className="text-[var(--accent-cyan)]">{hoverSpec.name}:</strong>{' '}
                    {explainMode === 'beginner' ? hoverSpec.beginnerPurpose : hoverSpec.purpose}
                  </span>
                ) : (
                  <span className="text-[var(--text-muted)]">
                    Hover or click any block, gate, matrix, bias, or operator inside the LSTM cell diagram.
                  </span>
                )}
              </div>

              <div className="overflow-auto rounded-xl border border-[var(--border-subtle)] bg-[#070d1d] p-2">
                <svg
                  viewBox="0 0 940 500"
                  role="img"
                  aria-label="Interactive 17-component LSTM cell architecture diagram"
                  style={{ width: `${Math.round(940 * zoom)}px`, maxWidth: 'none', height: 'auto' }}
                  className="mx-auto select-none"
                >
                  {/* Outer Cell Boundary */}
                  <rect x="115" y="30" width="710" height="405" rx="22" fill="#0d1730" stroke="#253b6e" strokeWidth="2" />
                  <text x="135" y="55" fill="#64748b" fontSize="12" fontWeight="700">LSTM CELL (TIME STEP t)</text>

                  {/* Top Cell State Highway */}
                  <line x1="92" y1="95" x2="290" y2="95" stroke="#22d3ee" strokeWidth="4" opacity={stage >= 3 ? 1 : 0.25} />
                  <line x1="330" y1="95" x2="540" y2="95" stroke="#22d3ee" strokeWidth="4" opacity={stage >= 8 ? 1 : 0.25} />
                  <line x1="580" y1="95" x2="845" y2="95" stroke="#22d3ee" strokeWidth="4" opacity={stage >= 10 ? 1 : 0.25} />

                  {/* Bottom Hidden & Concat Bus */}
                  <line x1="92" y1="395" x2="135" y2="395" stroke="#60a5fa" strokeWidth="3" opacity={stage >= 2 ? 1 : 0.25} />
                  <line x1="170" y1="452" x2="170" y2="415" stroke="#34d399" strokeWidth="3" opacity={stage >= 1 ? 1 : 0.25} />
                  {/* Concat to 4 gates */}
                  <path d="M 215 395 H 680" stroke="#60a5fa" strokeWidth="2.5" fill="none" opacity={stage >= 4 ? 1 : 0.25} />
                  <line x1="292" y1="395" x2="292" y2="346" stroke="#f59e0b" strokeWidth="2" opacity={stage >= 5 ? 1 : 0.25} />
                  <line x1="310" y1="318" x2="310" y2="299" stroke="#f59e0b" strokeWidth="2" opacity={stage >= 5 ? 1 : 0.25} />
                  <line x1="420" y1="395" x2="420" y2="346" stroke="#10b981" strokeWidth="2" opacity={stage >= 6 ? 1 : 0.25} />
                  <line x1="420" y1="318" x2="420" y2="299" stroke="#10b981" strokeWidth="2" opacity={stage >= 6 ? 1 : 0.25} />
                  <line x1="540" y1="395" x2="540" y2="346" stroke="#a78bfa" strokeWidth="2" opacity={stage >= 7 ? 1 : 0.25} />
                  <line x1="540" y1="318" x2="540" y2="299" stroke="#a78bfa" strokeWidth="2" opacity={stage >= 7 ? 1 : 0.25} />
                  <line x1="680" y1="395" x2="680" y2="346" stroke="#38bdf8" strokeWidth="2" opacity={stage >= 11 ? 1 : 0.25} />
                  <line x1="680" y1="318" x2="680" y2="299" stroke="#38bdf8" strokeWidth="2" opacity={stage >= 11 ? 1 : 0.25} />

                  {/* Gate Vertical Flows */}
                  <line x1="310" y1="245" x2="310" y2="115" stroke="#f59e0b" strokeWidth="2.5" opacity={stage >= 5 ? 1 : 0.25} />
                  <path d="M 420 245 V 175 H 460" stroke="#10b981" strokeWidth="2.5" fill="none" opacity={stage >= 6 ? 1 : 0.25} />
                  <path d="M 540 245 V 175 H 500" stroke="#a78bfa" strokeWidth="2.5" fill="none" opacity={stage >= 7 ? 1 : 0.25} />
                  <path d="M 480 155 V 135 H 560 V 115" stroke="#34d399" strokeWidth="2.5" fill="none" opacity={stage >= 9 ? 1 : 0.25} />

                  {/* Output Branch */}
                  <path d="M 650 95 V 150" stroke="#22d3ee" strokeWidth="2.5" fill="none" opacity={stage >= 10 ? 1 : 0.25} />
                  <path d="M 650 186 V 220 H 661" stroke="#22d3ee" strokeWidth="2" fill="none" opacity={stage >= 12 ? 1 : 0.25} />
                  <path d="M 680 245 V 239" stroke="#38bdf8" strokeWidth="2.5" fill="none" opacity={stage >= 11 ? 1 : 0.25} />
                  <path d="M 699 220 H 845" stroke="#60a5fa" strokeWidth="3.5" fill="none" opacity={stage >= 12 ? 1 : 0.25} />

                  {/* Animated Signal Particle when Auto-Play is on and Reduced Motion is off */}
                  {autoPlay && !reduceMotion && (
                    <circle r="5" fill="#22d3ee" className="motion-animated">
                      <animate attributeName="cx" values="140;310;560;840" dur="1.4s" repeatCount="indefinite" />
                      <animate attributeName="cy" values="95;95;95;95" dur="1.4s" repeatCount="indefinite" />
                    </circle>
                  )}

                  {/* Clickable Nodes */}
                  {/* C_prev */}
                  <g onClick={() => setSelectedId('C_prev')} onMouseEnter={() => setHoveredId('C_prev')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="12" y="75" width="80" height="40" rx="8" {...boxStyle('C_prev', '#0f2744', '#22d3ee')} />
                    <text x="52" y="94" textAnchor="middle" fill="#e2e8f0" fontSize="12" fontWeight="700">C_(t-1)</text>
                    {showValues && <text x="52" y="109" textAnchor="middle" fill="#22d3ee" fontSize="10">{liveValueMap.C_prev}</text>}
                  </g>

                  {/* h_prev */}
                  <g onClick={() => setSelectedId('h_prev')} onMouseEnter={() => setHoveredId('h_prev')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="12" y="375" width="80" height="40" rx="8" {...boxStyle('h_prev', '#132447', '#60a5fa')} />
                    <text x="52" y="394" textAnchor="middle" fill="#e2e8f0" fontSize="12" fontWeight="700">h_(t-1)</text>
                    {showValues && <text x="52" y="409" textAnchor="middle" fill="#93c5fd" fontSize="10">{liveValueMap.h_prev}</text>}
                  </g>

                  {/* x_t */}
                  <g onClick={() => setSelectedId('x_t')} onMouseEnter={() => setHoveredId('x_t')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="130" y="452" width="80" height="38" rx="8" {...boxStyle('x_t', '#0f2d29', '#34d399')} />
                    <text x="170" y="470" textAnchor="middle" fill="#e2e8f0" fontSize="12" fontWeight="700">x_t</text>
                    {showValues && <text x="170" y="484" textAnchor="middle" fill="#6ee7b7" fontSize="10">{liveValueMap.x_t}</text>}
                  </g>

                  {/* Concat */}
                  <g onClick={() => setSelectedId('concat')} onMouseEnter={() => setHoveredId('concat')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="135" y="375" width="80" height="40" rx="8" {...boxStyle('concat', '#1e293b', '#94a3b8')} />
                    <text x="175" y="394" textAnchor="middle" fill="#f8fafc" fontSize="11" fontWeight="700">Concat z_t</text>
                    {showValues && <text x="175" y="408" textAnchor="middle" fill="#cbd5e1" fontSize="9.5">{liveValueMap.concat}</text>}
                  </g>

                  {/* Forget Gate: W_f, b_f, sigma */}
                  <g onClick={() => setSelectedId('W_f')} onMouseEnter={() => setHoveredId('W_f')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="240" y="318" width="54" height="28" rx="5" {...boxStyle('W_f', '#2e1d0b', '#f59e0b')} />
                    <text x="267" y="336" textAnchor="middle" fill="#fde68a" fontSize="11" fontWeight="700">W_f</text>
                  </g>
                  <g onClick={() => setSelectedId('b_f')} onMouseEnter={() => setHoveredId('b_f')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="300" y="318" width="42" height="28" rx="5" {...boxStyle('b_f', '#2e1d0b', '#f59e0b')} />
                    <text x="321" y="336" textAnchor="middle" fill="#fde68a" fontSize="11" fontWeight="700">b_f</text>
                  </g>
                  <g onClick={() => setSelectedId('forget_sig')} onMouseEnter={() => setHoveredId('forget_sig')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="255" y="245" width="110" height="54" rx="10" {...boxStyle('forget_sig', '#382208', '#f59e0b')} />
                    <text x="310" y="266" textAnchor="middle" fill="#fef3c7" fontSize="12" fontWeight="700">Forget σ</text>
                    {showFormulas && <text x="310" y="281" textAnchor="middle" fill="#fcd34d" fontSize="9.5">σ(W_f z_t + b_f)</text>}
                    {showValues && <text x="310" y="294" textAnchor="middle" fill="#ffffff" fontSize="10">{liveValueMap.forget_sig}</text>}
                  </g>

                  {/* Input Gate: W_i, b_i, sigma */}
                  <g onClick={() => setSelectedId('W_i')} onMouseEnter={() => setHoveredId('W_i')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="380" y="318" width="48" height="28" rx="5" {...boxStyle('W_i', '#062c22', '#10b981')} />
                    <text x="404" y="336" textAnchor="middle" fill="#a7f3d0" fontSize="11" fontWeight="700">W_i</text>
                  </g>
                  <g onClick={() => setSelectedId('b_i')} onMouseEnter={() => setHoveredId('b_i')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="433" y="318" width="38" height="28" rx="5" {...boxStyle('b_i', '#062c22', '#10b981')} />
                    <text x="452" y="336" textAnchor="middle" fill="#a7f3d0" fontSize="11" fontWeight="700">b_i</text>
                  </g>
                  <g onClick={() => setSelectedId('input_sig')} onMouseEnter={() => setHoveredId('input_sig')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="372" y="245" width="96" height="54" rx="10" {...boxStyle('input_sig', '#083529', '#10b981')} />
                    <text x="420" y="266" textAnchor="middle" fill="#d1fae5" fontSize="12" fontWeight="700">Input σ</text>
                    {showFormulas && <text x="420" y="281" textAnchor="middle" fill="#6ee7b7" fontSize="9.5">σ(W_i z_t + b_i)</text>}
                    {showValues && <text x="420" y="294" textAnchor="middle" fill="#ffffff" fontSize="10">{liveValueMap.input_sig}</text>}
                  </g>

                  {/* Candidate State: W_C, b_C, tanh */}
                  <g onClick={() => setSelectedId('W_C')} onMouseEnter={() => setHoveredId('W_C')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="492" y="318" width="48" height="28" rx="5" {...boxStyle('W_C', '#241547', '#a78bfa')} />
                    <text x="516" y="336" textAnchor="middle" fill="#ddd6fe" fontSize="11" fontWeight="700">W_C</text>
                  </g>
                  <g onClick={() => setSelectedId('b_C')} onMouseEnter={() => setHoveredId('b_C')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="545" y="318" width="38" height="28" rx="5" {...boxStyle('b_C', '#241547', '#a78bfa')} />
                    <text x="564" y="336" textAnchor="middle" fill="#ddd6fe" fontSize="11" fontWeight="700">b_C</text>
                  </g>
                  <g onClick={() => setSelectedId('cand_tanh')} onMouseEnter={() => setHoveredId('cand_tanh')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="488" y="245" width="104" height="54" rx="10" {...boxStyle('cand_tanh', '#2a1854', '#a78bfa')} />
                    <text x="540" y="266" textAnchor="middle" fill="#ede9fe" fontSize="11.5" fontWeight="700">Candidate tanh</text>
                    {showFormulas && <text x="540" y="281" textAnchor="middle" fill="#c4b5fd" fontSize="9.5">tanh(W_C z_t + b_C)</text>}
                    {showValues && <text x="540" y="294" textAnchor="middle" fill="#ffffff" fontSize="10">{liveValueMap.cand_tanh}</text>}
                  </g>

                  {/* Output Gate: W_o, b_o, sigma */}
                  <g onClick={() => setSelectedId('W_o')} onMouseEnter={() => setHoveredId('W_o')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="635" y="318" width="48" height="28" rx="5" {...boxStyle('W_o', '#0c2b47', '#38bdf8')} />
                    <text x="659" y="336" textAnchor="middle" fill="#bae6fd" fontSize="11" fontWeight="700">W_o</text>
                  </g>
                  <g onClick={() => setSelectedId('b_o')} onMouseEnter={() => setHoveredId('b_o')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="688" y="318" width="38" height="28" rx="5" {...boxStyle('b_o', '#0c2b47', '#38bdf8')} />
                    <text x="707" y="336" textAnchor="middle" fill="#bae6fd" fontSize="11" fontWeight="700">b_o</text>
                  </g>
                  <g onClick={() => setSelectedId('output_sig')} onMouseEnter={() => setHoveredId('output_sig')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="625" y="245" width="110" height="54" rx="10" {...boxStyle('output_sig', '#0e3252', '#38bdf8')} />
                    <text x="680" y="266" textAnchor="middle" fill="#e0f2fe" fontSize="12" fontWeight="700">Output σ</text>
                    {showFormulas && <text x="680" y="281" textAnchor="middle" fill="#7dd3fc" fontSize="9.5">σ(W_o z_t + b_o)</text>}
                    {showValues && <text x="680" y="294" textAnchor="middle" fill="#ffffff" fontSize="10">{liveValueMap.output_sig}</text>}
                  </g>

                  {/* Operators: mul_f, mul_i, add_C, out_tanh, mul_o */}
                  <g onClick={() => setSelectedId('mul_f')} onMouseEnter={() => setHoveredId('mul_f')} onMouseLeave={() => setHoveredId(null)}>
                    <circle cx="310" cy="95" r="20" {...boxStyle('mul_f', '#1e293b', '#f59e0b')} />
                    <text x="310" y="100" textAnchor="middle" fill="#fde68a" fontSize="16" fontWeight="700">×</text>
                    {showValues && <text x="310" y="68" textAnchor="middle" fill="#fcd34d" fontSize="10">{liveValueMap.mul_f}</text>}
                  </g>

                  <g onClick={() => setSelectedId('mul_i')} onMouseEnter={() => setHoveredId('mul_i')} onMouseLeave={() => setHoveredId(null)}>
                    <circle cx="480" cy="175" r="20" {...boxStyle('mul_i', '#1e293b', '#10b981')} />
                    <text x="480" y="180" textAnchor="middle" fill="#a7f3d0" fontSize="16" fontWeight="700">×</text>
                    {showValues && <text x="480" y="209" textAnchor="middle" fill="#6ee7b7" fontSize="10">{liveValueMap.mul_i}</text>}
                  </g>

                  <g onClick={() => setSelectedId('add_C')} onMouseEnter={() => setHoveredId('add_C')} onMouseLeave={() => setHoveredId(null)}>
                    <circle cx="560" cy="95" r="20" {...boxStyle('add_C', '#1e293b', '#22d3ee')} />
                    <text x="560" y="101" textAnchor="middle" fill="#cffafe" fontSize="18" fontWeight="700">+</text>
                  </g>

                  <g onClick={() => setSelectedId('out_tanh')} onMouseEnter={() => setHoveredId('out_tanh')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="615" y="150" width="70" height="36" rx="18" {...boxStyle('out_tanh', '#1e1b4b', '#a78bfa')} />
                    <text x="650" y="172" textAnchor="middle" fill="#ede9fe" fontSize="12" fontWeight="700">tanh</text>
                  </g>

                  <g onClick={() => setSelectedId('mul_o')} onMouseEnter={() => setHoveredId('mul_o')} onMouseLeave={() => setHoveredId(null)}>
                    <circle cx="680" cy="220" r="19" {...boxStyle('mul_o', '#1e293b', '#38bdf8')} />
                    <text x="680" y="225" textAnchor="middle" fill="#bae6fd" fontSize="16" fontWeight="700">×</text>
                  </g>

                  {/* Outputs C_t and h_t */}
                  <g onClick={() => setSelectedId('C_t')} onMouseEnter={() => setHoveredId('C_t')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="845" y="75" width="84" height="40" rx="8" {...boxStyle('C_t', '#0f2744', '#22d3ee')} />
                    <text x="887" y="94" textAnchor="middle" fill="#e2e8f0" fontSize="12" fontWeight="700">C_t</text>
                    {showValues && <text x="887" y="109" textAnchor="middle" fill="#22d3ee" fontSize="10">{liveValueMap.C_t}</text>}
                  </g>

                  <g onClick={() => setSelectedId('h_t')} onMouseEnter={() => setHoveredId('h_t')} onMouseLeave={() => setHoveredId(null)}>
                    <rect x="845" y="200" width="84" height="40" rx="8" {...boxStyle('h_t', '#132447', '#60a5fa')} />
                    <text x="887" y="219" textAnchor="middle" fill="#e2e8f0" fontSize="12" fontWeight="700">h_t</text>
                    {showValues && <text x="887" y="234" textAnchor="middle" fill="#93c5fd" fontSize="10">{liveValueMap.h_t}</text>}
                  </g>
                </svg>
              </div>
            </div>

            {/* Contextual Component Inspection Panel */}
            <aside className="lab-card p-5 space-y-3 text-xs">
              <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-2">
                <span className="text-[11px] font-bold uppercase tracking-wider text-[var(--accent-cyan)]">
                  Component Inspector
                </span>
                <span className="font-mono px-2 py-0.5 rounded bg-[var(--bg-elevated)]">
                  Val: {liveValueMap[selectedId]}
                </span>
              </div>
              <h2 className="text-lg font-bold">{activeSpec.name}</h2>
              <div className="p-2.5 rounded-lg bg-[var(--bg-canvas)] border border-[var(--border-subtle)]">
                <KaTeXBlock latex={activeSpec.formula} displayMode />
              </div>

              <div className="space-y-2">
                <div>
                  <span className="font-bold text-[var(--text-primary)]">Purpose: </span>
                  <span className="text-[var(--text-secondary)]">
                    {explainMode === 'beginner' ? activeSpec.beginnerPurpose : activeSpec.purpose}
                  </span>
                </div>
                <div>
                  <span className="font-bold text-[var(--text-primary)]">Inputs: </span>
                  <span className="text-[var(--text-secondary)]">{activeSpec.inputs}</span>
                </div>
                <div>
                  <span className="font-bold text-[var(--text-primary)]">Outputs: </span>
                  <span className="text-[var(--text-secondary)]">{activeSpec.outputs}</span>
                </div>
                <div>
                  <span className="font-bold text-[var(--text-primary)]">Tensor Dimensions: </span>
                  <code className="text-[var(--accent-cyan)]">{activeSpec.dimensions}</code>
                </div>
                <div className="p-2.5 rounded-lg bg-[var(--bg-elevated)]">
                  <strong>Live Numerical Value (Canonical 1D Preset):</strong>{' '}
                  <code className="tone-emerald font-bold">{liveValueMap[selectedId]}</code>
                </div>
                <div>
                  <span className="font-bold text-[var(--text-primary)]">Practical Analogy: </span>
                  <span className="text-[var(--text-secondary)]">{activeSpec.analogy}</span>
                </div>
                <div>
                  <span className="font-bold text-[var(--text-primary)]">Next Component: </span>
                  <span className="tone-blue font-semibold">{activeSpec.nextComponent}</span>
                </div>
                <div className="p-2.5 rounded-lg border badge-amber">
                  <strong>Common Mistake: </strong>
                  {activeSpec.mistakes}
                </div>
              </div>
            </aside>
          </div>
        </>
      )}

      {/* Unrolled 5-Step LSTM Architecture Tab */}
      {viewTab === 'unrolled' && (
        <div className="lab-card p-5 space-y-5">
          <div>
            <h2 className="text-base font-bold">Unrolled 5-Time-Step LSTM Architecture (Shared Weights Across Time)</h2>
            <p className="text-xs text-[var(--text-secondary)]">
              Observe how both Cell State C_t (top cyan conveyor) and Hidden State h_t (blue working stream) propagate
              across 5 time steps using the exact same shared parameter matrices. Click any cell to inspect its internal gates.
            </p>
          </div>

          <div className="overflow-x-auto pb-2">
            <div className="min-w-[760px] flex items-stretch gap-3">
              {unrolledTraces.map((tr, idx) => {
                const isSel = selectedStep === idx;
                return (
                  <React.Fragment key={idx}>
                    <button
                      type="button"
                      onClick={() => setSelectedStep(idx)}
                      className={`flex-1 p-3.5 rounded-xl border text-left transition-all ${
                        isSel
                          ? 'border-[var(--accent-cyan)] bg-[var(--bg-elevated)] shadow-md'
                          : 'border-[var(--border-subtle)] bg-[var(--bg-surface)] hover:border-[var(--accent-blue)]'
                      }`}
                    >
                      <div className="flex items-center justify-between mb-2">
                        <span className="text-xs font-bold text-[var(--accent-cyan)]">LSTM Cell t={idx + 1}</span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-[var(--bg-canvas)] font-mono">
                          Shared θ
                        </span>
                      </div>
                      <div className="space-y-1 font-mono text-[11px]">
                        <div className="tone-emerald">x_{idx + 1} = {tr.x_t[0].toFixed(2)}</div>
                        <div className="tone-cyan">C_{idx + 1} = {tr.C_t[0].toFixed(4)}</div>
                        <div className="tone-blue">h_{idx + 1} = {tr.h_t[0].toFixed(4)}</div>
                      </div>
                    </button>
                    {idx < 4 && (
                      <div className="flex flex-col justify-center items-center text-[10px] font-mono text-[var(--text-muted)] shrink-0">
                        <span className="tone-cyan">C_{idx + 1} →</span>
                        <span className="tone-blue mt-2">h_{idx + 1} →</span>
                      </div>
                    )}
                  </React.Fragment>
                );
              })}
            </div>
          </div>

          {/* Selected Step Internal Breakdown */}
          {(() => {
            const st = unrolledTraces[selectedStep];
            return (
              <div className="lab-elevated p-4 grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3 text-xs font-mono">
                <div><div className="text-[var(--text-muted)]">Input x_{selectedStep + 1}</div><div className="font-bold">{st.x_t[0].toFixed(4)}</div></div>
                <div><div className="text-[var(--text-muted)]">Forget f_{selectedStep + 1}</div><div className="font-bold tone-amber">{st.f_t[0].toFixed(4)}</div></div>
                <div><div className="text-[var(--text-muted)]">Input i_{selectedStep + 1}</div><div className="font-bold tone-emerald">{st.i_t[0].toFixed(4)}</div></div>
                <div><div className="text-[var(--text-muted)]">Cand C̃_{selectedStep + 1}</div><div className="font-bold tone-violet">{st.C_tilde[0].toFixed(4)}</div></div>
                <div><div className="text-[var(--text-muted)]">Cell C_{selectedStep + 1}</div><div className="font-bold tone-cyan">{st.C_t[0].toFixed(4)}</div></div>
                <div><div className="text-[var(--text-muted)]">Hidden h_{selectedStep + 1}</div><div className="font-bold tone-blue">{st.h_t[0].toFixed(4)}</div></div>
              </div>
            );
          })()}
        </div>
      )}
    </div>
  );
};
