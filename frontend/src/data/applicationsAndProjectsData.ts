export interface RealWorldAppSpec {
  id: string;
  number: number;
  title: string;
  tagline: string;
  problemStatement: string;
  datasetDescription: string;
  dataPreprocessing: string;
  architecture: string;
  mathematics: string;
  implementationNotes: string;
  trainingNotes: string;
  predictionBehavior: string;
  evaluationMetrics: string;
  limitations: string;
  exercise: string;
  sampleCode: string;
  interactiveMode: 'timeseries' | 'weather' | 'stock' | 'textgen' | 'sentiment' | 'speech' | 'energy';
}

export const REAL_WORLD_APPLICATIONS: RealWorldAppSpec[] = [
  {
    id: 'app-1',
    number: 1,
    title: 'Time-Series Forecasting',
    tagline: 'Predicting future numeric observations from sliding historical windows',
    problemStatement: 'Given past observations [x_(t-T+1), ..., x_t], predict future value x_(t+1) (or multi-step horizon x_(t+1..t+k)).',
    datasetDescription: 'Composite Harmonic Oscillator (140 continuous observations combining slow and fast periodicities).',
    dataPreprocessing: 'Chronological train/val split (75%/25%), MinMax scaling fit strictly on training slice to [-1, 1], sliding window length T=10.',
    architecture: 'Input(T, 1) -> LSTM(16 units) -> Dense(1).',
    mathematics: 'h_T summarizes window dynamics; y_hat = W_y h_T + b_y minimizes MSE = mean((y_hat - y)^2).',
    implementationNotes: 'Use PyTorch nn.LSTM(1, 16, batch_first=True) followed by nn.Linear(16, 1) on out[:, -1, :].',
    trainingNotes: 'Adam optimizer (lr=0.015), 25 epochs, gradient clipping max_norm=2.0.',
    predictionBehavior: 'Model tracks amplitude and phase turnaround points across the validation horizon.',
    evaluationMetrics: 'MAE, MSE, RMSE (in original units), and R² variance explained.',
    limitations: 'Multi-step recursive forecasting accumulates error when predictions feed back as inputs; non-stationary regime shifts degrade performance.',
    exercise: 'Increase forecast horizon or change window length from 4 to 14 and observe RMSE impact.',
    sampleCode: `import torch, torch.nn as nn\nclass Forecaster(nn.Module):\n    def __init__(self):\n        super().__init__()\n        self.lstm = nn.LSTM(1, 16, batch_first=True)\n        self.fc = nn.Linear(16, 1)\n    def forward(self, x):\n        out, _ = self.lstm(x)\n        return self.fc(out[:, -1, :])`,
    interactiveMode: 'timeseries',
  },
  {
    id: 'app-2',
    number: 2,
    title: 'Weather Forecasting',
    tagline: 'Educational modeling of temperature, humidity, rainfall, and wind sequences',
    problemStatement: 'Forecast next-hour meteorological variables from multi-hour historical sensor logs.',
    datasetDescription: 'Educational synthetic hourly meteorological signals for Temperature (°C), Humidity (%), Rainfall (mm/h), and Wind Speed (km/h).',
    dataPreprocessing: 'Diurnal phase normalization, missing-value forward interpolation, chronological split without shuffling.',
    architecture: 'Input(T, 1) -> LSTM(16) -> Dense(1) (selectable per weather channel).',
    mathematics: 'Captures 24-hour diurnal inertia in C_t while reacting to short-term gust fluctuations via i_t.',
    implementationNotes: 'Each channel exhibits distinct smoothness and autocorrelation; switch channels interactively below.',
    trainingNotes: 'Note clearly: this is an educational forecasting demo, NOT an operational Numerical Weather Prediction (NWP) physics simulation!',
    predictionBehavior: 'Temperature follows smooth 24h cycles accurately; spiky rainfall is inherently harder and shows higher residuals.',
    evaluationMetrics: 'RMSE in physical units (°C, %, mm/h, km/h) and R².',
    limitations: 'Single-station 1D series lacks spatial atmospheric pressure grids, radar, and thermodynamic PDE constraints used in operational meteorology.',
    exercise: 'Compare Temperature R² vs Rainfall R² and explain why smooth periodic signals yield higher R².',
    sampleCode: `# Channel-selectable weather LSTM pipeline\n# Always distinguish educational time-series demos from NWP forecasts\nseq_len = 12\nmodel = nn.LSTM(input_size=1, hidden_size=16, batch_first=True)`,
    interactiveMode: 'weather',
  },
  {
    id: 'app-3',
    number: 3,
    title: 'Stock Price Sequence Analysis',
    tagline: 'Studying trended financial sequences, data leakage traps, and uncertainty',
    problemStatement: 'Analyze sequential price curves while rigorously understanding why financial markets challenge neural forecasting.',
    datasetDescription: 'Synthetic Trended Price Index (educational demonstration curve — NOT live market data and NOT investment advice).',
    dataPreprocessing: 'Chronological split (never random k-fold!), returns vs raw price scaling, zero future-bar leakage.',
    architecture: 'Input(T, 1) -> LSTM(12) -> Dense(1).',
    mathematics: 'When prices follow near-random-walk dynamics x_t = x_(t-1) + eps_t, minimizing MSE often mimics persistence x_hat_(t+1) ≈ x_t.',
    implementationNotes: 'Always inspect residuals and compare against a naive "yesterday = today" baseline!',
    trainingNotes: 'High R² on raw price levels can be misleading due to non-stationary trend; evaluate directional accuracy and returns.',
    predictionBehavior: 'Demonstrates lagged tracking and sensitivity to out-of-sample drift.',
    evaluationMetrics: 'MAE, RMSE, and honest baseline comparison.',
    limitations: 'CRITICAL DISCLAIMER: Real financial markets are driven by exogenous news, order-book microstructure, and regime shifts (Efficient Market Hypothesis). Educational LSTM outputs are NEVER financial or investment advice.',
    exercise: 'Notice how raw-price R² looks high even when one-step residuals remain noisy—why is naive persistence a tough baseline?',
    sampleCode: `# Educational demo only — NOT investment advice\n# Evaluate against naive persistence: y_hat[t] = x[t-1]\nnaive_mae = np.mean(np.abs(actuals[1:] - actuals[:-1]))`,
    interactiveMode: 'stock',
  },
  {
    id: 'app-4',
    number: 4,
    title: 'Text Generation',
    tagline: 'Character-level sequence prediction and next-token probability sampling',
    problemStatement: 'Given a sequence of characters c_1..c_T, predict the probability distribution over the next character c_(T+1).',
    datasetDescription: 'User-editable sample text corpus (defaulting to an educational AI/LSTM passage).',
    dataPreprocessing: 'Build character vocabulary char->int, create sliding character windows of length 8–12, integer-encode sequences.',
    architecture: 'Embedding(V, 16) -> LSTM(32) -> Linear(32, V) -> Softmax.',
    mathematics: 'P(c_(t+1) | c_<=t) = softmax(W_y h_t + b_y) trained via Cross-Entropy loss.',
    implementationNotes: 'Powered live by PyTorch CharLSTM on the FastAPI backend (or local Bigram/Markov preview if offline).',
    trainingNotes: '35 rapid Adam epochs fit small corpora in < 0.5s on CPU.',
    predictionBehavior: 'Inspect the top-3 predicted next characters and probabilities at each generation step!',
    evaluationMetrics: 'Cross-entropy loss / perplexity and generated text coherence.',
    limitations: 'Tiny character models overfit small user corpora quickly and lack semantic world knowledge of large Transformers.',
    exercise: 'Enter a repetitive rhythmic rhyme or code snippet in the corpus box and observe how generated characters mirror its patterns.',
    sampleCode: `class CharLSTM(nn.Module):\n    def __init__(self, vocab_size):\n        super().__init__()\n        self.emb = nn.Embedding(vocab_size, 16)\n        self.lstm = nn.LSTM(16, 32, batch_first=True)\n        self.fc = nn.Linear(32, vocab_size)`,
    interactiveMode: 'textgen',
  },
  {
    id: 'app-5',
    number: 5,
    title: 'Sentiment Analysis',
    tagline: 'Many-to-One text classification with token embeddings and hidden-state tracking',
    problemStatement: 'Classify an input sentence as Positive or Negative by reading tokens sequentially into an LSTM.',
    datasetDescription: 'Curated educational review phrases labeled Positive (1) or Negative (0).',
    dataPreprocessing: 'Lowercase tokenization, vocabulary mapping with <pad> and <unk>, sequence padding.',
    architecture: 'Embedding(V, 12) -> LSTM(16) -> Linear(16, 1) -> Sigmoid.',
    mathematics: 'Binary Cross-Entropy Loss; final hidden state norm ||h_t|| tracks cumulative evidence across tokens.',
    implementationNotes: 'Type any sentence below to view tokens, token IDs, per-token hidden-state norms, and predicted probability.',
    trainingNotes: 'Trained live in PyTorch on the backend (or transparent keyword-lexicon demo if offline).',
    predictionBehavior: 'Watch hidden-state norm evolve as sentiment-bearing words enter the LSTM.',
    evaluationMetrics: 'Binary accuracy, probability calibration, BCE loss.',
    limitations: 'Small-vocab educational models mark unseen words as <unk>; real NLP uses subword BPE tokenizers and large corpora.',
    exercise: 'Compare "the model is accurate and fast" vs "slow broken predictions and awful overfitting".',
    sampleCode: `class SentimentLSTM(nn.Module):\n    def __init__(self, vocab_size):\n        super().__init__()\n        self.emb = nn.Embedding(vocab_size, 12, padding_idx=0)\n        self.lstm = nn.LSTM(12, 16, batch_first=True)\n        self.head = nn.Linear(16, 1)`,
    interactiveMode: 'sentiment',
  },
  {
    id: 'app-6',
    number: 6,
    title: 'Speech and Audio Sequences',
    tagline: 'Acoustic sampling, frame-by-frame spectrograms, and sequential classification',
    problemStatement: 'Process time-varying acoustic frequency frames (MFCCs / Mel-spectrograms) to classify spoken commands or acoustic events.',
    datasetDescription: 'Interactive synthetic acoustic spectrogram generator (Vowel Formant vs Chirp Sweep vs Percussive Burst).',
    dataPreprocessing: 'Audio sampling (16 kHz) -> Short-Time Fourier Transform (STFT) frames (25 ms window, 10 ms hop) -> Mel-filterbank log-energy.',
    architecture: 'Input(Frames, FreqBins) -> BiLSTM(32) -> GlobalPool/Final -> Dense(Classes).',
    mathematics: 'Each time frame x_t is a vector of spectral energies across frequency bands; LSTM tracks formant trajectories df/dt.',
    implementationNotes: 'Explore frequency-over-time spectrogram heatmaps and frame-wise hidden-state energy below.',
    trainingNotes: 'Bidirectional LSTMs excel on offline audio clips because acoustic coarticulation depends on both past and upcoming phonemes.',
    predictionBehavior: 'Distinguishes steady harmonic formants from rising pitch chirps and transient bursts.',
    evaluationMetrics: 'Frame/utterance classification accuracy, confusion matrix.',
    limitations: 'Raw waveform modeling at 16,000 samples/sec is too long for plain LSTM without frontend STFT/convolutional downsampling.',
    exercise: 'Switch between "Steady Vowel", "Rising Chirp", and "Percussive Impulse" to inspect how spectral features evolve over time steps.',
    sampleCode: `# Audio spectrogram sequence shape: (batch, time_frames, mel_bins)\nspec_lstm = nn.LSTM(input_size=40, hidden_size=64, num_layers=2, batch_first=True, bidirectional=True)`,
    interactiveMode: 'speech',
  },
  {
    id: 'app-7',
    number: 7,
    title: 'Energy Consumption Forecasting',
    tagline: 'Modeling hourly demand, dual diurnal peaks, and seasonal load patterns',
    problemStatement: 'Predict hourly electrical grid load (kWh) from historical consumption windows.',
    datasetDescription: 'Hourly Grid Load Curve (140 hours featuring morning/evening dual peaks and multi-day modulation).',
    dataPreprocessing: 'Feature scaling on training hours, sliding window T=12 or T=24 capturing full daily cycle.',
    architecture: 'Input(T, 1) -> Stacked/Single LSTM(16) -> Dense(1).',
    mathematics: 'Seasonal harmonics require long-window retention; C_t tracks baseline daily load while h_t tracks hourly ramps.',
    implementationNotes: 'Run live training in the interactive panel below and inspect actual vs predicted kWh and residuals.',
    trainingNotes: 'Window lengths >= 12 capture the transition between morning rise and evening peak.',
    predictionBehavior: 'Accurately forecasts both morning and evening load crests.',
    evaluationMetrics: 'MAE (kWh), RMSE (kWh), and R².',
    limitations: 'Real utility grids also depend on calendar holidays, ambient weather, and industrial schedules (multivariate inputs).',
    exercise: 'Run training with seqLength=4 vs seqLength=16 on Energy Consumption and compare RMSE!',
    sampleCode: `# Energy load forecasting with multivariate features (load, temp, hour_sin, hour_cos)\nmodel = nn.LSTM(input_size=4, hidden_size=32, num_layers=2, batch_first=True, dropout=0.2)`,
    interactiveMode: 'energy',
  },
];

export interface CapstoneProjectSpec {
  id: string;
  number: number;
  title: string;
  difficulty: 'beginner' | 'intermediate' | 'advanced';
  problemStatement: string;
  objectives: string[];
  dataset: string;
  prerequisites: string[];
  architecture: string;
  steps: string[];
  completeCode: string;
  evaluation: string;
  expectedResults: string;
  interpretation: string;
  extensions: string[];
}

export const CAPSTONE_PROJECTS: CapstoneProjectSpec[] = [
  {
    id: 'proj-1',
    number: 1,
    title: 'Build an LSTM from Scratch Using NumPy',
    difficulty: 'intermediate',
    problemStatement: 'Implement the complete forward pass of an LSTM cell and multi-step unroller using only pure NumPy—no PyTorch or TensorFlow.',
    objectives: ['Translate all 6 canonical equations to NumPy matrix operations', 'Verify output matches PyTorch nn.LSTMCell to 1e-6'],
    dataset: 'Canonical synthetic 3-step sequence x = [[0.8, -0.2], [0.1, 0.9], [-0.5, 0.4]].',
    prerequisites: ['Module 4', 'Mathematical Playground', 'Python Coding Lab'],
    architecture: 'Single LSTMCell(input_dim=2, hidden_dim=3).',
    steps: ['Implement numerically stable sigmoid(z).', 'Concatenate z_t = np.concatenate([h_prev, x_t]).', 'Compute f_t, i_t, C_tilde, C_t, o_t, h_t.', 'Loop over sequence steps t=0..T-1.'],
    completeCode: `import numpy as np

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))

class NumpyLSTMCell:
    def __init__(self, input_dim, hidden_dim, seed=42):
        rng = np.random.default_rng(seed)
        z_dim = input_dim + hidden_dim
        self.W_f = rng.normal(0, 0.3, (hidden_dim, z_dim))
        self.b_f = np.ones(hidden_dim) * 0.5
        self.W_i = rng.normal(0, 0.3, (hidden_dim, z_dim))
        self.b_i = np.zeros(hidden_dim)
        self.W_c = rng.normal(0, 0.3, (hidden_dim, z_dim))
        self.b_c = np.zeros(hidden_dim)
        self.W_o = rng.normal(0, 0.3, (hidden_dim, z_dim))
        self.b_o = np.zeros(hidden_dim)

    def step(self, x_t, h_prev, c_prev):
        z = np.concatenate([h_prev, x_t])
        f_t = sigmoid(self.W_f @ z + self.b_f)
        i_t = sigmoid(self.W_i @ z + self.b_i)
        c_tilde = np.tanh(self.W_c @ z + self.b_c)
        c_t = f_t * c_prev + i_t * c_tilde
        o_t = sigmoid(self.W_o @ z + self.b_o)
        h_t = o_t * np.tanh(c_t)
        return h_t, c_t

cell = NumpyLSTMCell(2, 3)
h, c = np.zeros(3), np.zeros(3)
for t, x in enumerate([[0.8, -0.2], [0.1, 0.9], [-0.5, 0.4]], 1):
    h, c = cell.step(np.array(x), h, c)
    print(f"t={t} h={np.round(h, 4)} C={np.round(c, 4)}")`,
    evaluation: 'Verify boundedness: all h_t entries lie strictly in (-1, 1) while C_t entries remain finite.',
    expectedResults: 'Prints exact 3D h_t and C_t vectors at steps t=1, 2, 3.',
    interpretation: 'You can inspect every gate vector directly without black-box framework abstractions.',
    extensions: ['Add batched (B, D) matrix multiplication', 'Compare exact outputs against torch.nn.LSTMCell by copying weights'],
  },
  {
    id: 'proj-2',
    number: 2,
    title: 'Time-Series Forecasting Model Using Keras',
    difficulty: 'beginner',
    problemStatement: 'Build, compile, and train a TensorFlow/Keras LSTM forecaster on a noisy multi-frequency time series.',
    objectives: ['Prepare sliding-window 3D arrays', 'Avoid scaling data leakage', 'Evaluate MAE and RMSE on held-out test tail'],
    dataset: '150-point harmonic + trend time series.',
    prerequisites: ['Training Laboratory', 'Sequence Representation'],
    architecture: 'Input(12, 1) -> LSTM(24) -> Dense(1).',
    steps: ['Split chronologically 80/20.', 'Scale using training min/max.', 'Generate (samples, 12, 1) windows.', 'Compile with Adam + MSE and train 30 epochs.'],
    completeCode: `import numpy as np
# TensorFlow/Keras Reference Implementation
from tensorflow import keras

t = np.linspace(0, 30, 150)
series = np.sin(t) + 0.3 * np.cos(2.3 * t)
split = 120
train_min, train_max = series[:split].min(), series[:split].max()
scaled = (series - train_min) / (train_max - train_min)

def make_windows(arr, T=12):
    X, y = [], []
    for i in range(len(arr) - T):
        X.append(arr[i:i+T, None])
        y.append(arr[i+T])
    return np.array(X), np.array(y)

X_tr, y_tr = make_windows(scaled[:split], 12)
X_te, y_te = make_windows(scaled[split-12:], 12)

model = keras.Sequential([
    keras.layers.Input(shape=(12, 1)),
    keras.layers.LSTM(24),
    keras.layers.Dense(1)
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
# model.fit(X_tr, y_tr, epochs=30, batch_size=16, validation_data=(X_te, y_te))`,
    evaluation: 'Measure test MAE and RMSE after inverse-scaling predictions back to original units.',
    expectedResults: 'Validation MSE drops sharply within 20–30 epochs.',
    interpretation: 'Proper windowing and leakage-free scaling produce reliable phase tracking.',
    extensions: ['Add EarlyStopping callback', 'Predict 5 steps ahead autoregressively'],
  },
  {
    id: 'proj-3',
    number: 3,
    title: 'Sentiment Classification Model',
    difficulty: 'intermediate',
    problemStatement: 'Classify variable-length text reviews as Positive or Negative using an Embedding + LSTM classifier in PyTorch.',
    objectives: ['Build word vocabulary & integer tokenizer', 'Use nn.Embedding + nn.LSTM + BCEWithLogitsLoss'],
    dataset: 'Labeled educational sentiment sentences.',
    prerequisites: ['Application 5', 'Python Coding Lab'],
    architecture: 'Embedding(V, 16) -> LSTM(24) -> Linear(24, 1).',
    steps: ['Tokenize and index words.', 'Pad sequences to uniform batch length.', 'Extract final time step output[:, -1, :].', 'Train with BCEWithLogitsLoss.'],
    completeCode: `import torch
import torch.nn as nn

class SentimentClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=16, hidden_dim=24):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, token_ids):
        embedded = self.embedding(token_ids)
        out, (h_n, _) = self.lstm(embedded)
        return self.classifier(h_n[-1]).squeeze(-1)

model = SentimentClassifier(vocab_size=200)
sample_ids = torch.randint(1, 200, (4, 10))
logits = model(sample_ids)
print("Logits shape:", logits.shape, "Probs:", torch.sigmoid(logits).detach().round(decimals=3))`,
    evaluation: 'Track binary accuracy and ROC-AUC on held-out sentences.',
    expectedResults: 'Outputs logits of shape (batch_size,) and probabilities in (0, 1).',
    interpretation: 'Final hidden state h_n[-1] encodes polarity across negation words like "not good".',
    extensions: ['Pack padded sequences with pack_padded_sequence', 'Make LSTM bidirectional'],
  },
  {
    id: 'proj-4',
    number: 4,
    title: 'Character-Level Text Generator',
    difficulty: 'intermediate',
    problemStatement: 'Train an autoregressive character-level LSTM that predicts the next character and samples creative text with temperature.',
    objectives: ['Implement character vocabulary mapping', 'Apply temperature-scaled softmax sampling'],
    dataset: 'Short rhythmic poem or technical documentation corpus.',
    prerequisites: ['Application 4', 'Forward Propagation'],
    architecture: 'Embedding(V, 16) -> LSTM(48) -> Linear(48, V).',
    steps: ['Map unique chars to IDs.', 'Slice (input, next_char) pairs.', 'Train with CrossEntropyLoss.', 'Sample autoregressively using temperature tau.'],
    completeCode: `import torch, torch.nn as nn

text = "long short term memory learns long dependencies cleanly. " * 4
chars = sorted(set(text))
c2i = {c: i for i, c in enumerate(chars)}
i2c = {i: c for c, i in c2i.items()}

class CharGen(nn.Module):
    def __init__(self, V):
        super().__init__()
        self.emb = nn.Embedding(V, 16)
        self.lstm = nn.LSTM(16, 48, batch_first=True)
        self.fc = nn.Linear(48, V)
    def forward(self, x, state=None):
        out, state = self.lstm(self.emb(x), state)
        return self.fc(out), state

model = CharGen(len(chars))
seed = torch.tensor([[c2i[c] for c in "long short"]])
logits, _ = model(seed)
probs = torch.softmax(logits[0, -1] / 0.8, dim=0)
print("Top next char:", i2c[int(torch.argmax(probs))])`,
    evaluation: 'Measure cross-entropy loss and inspect spelling coherence across temperatures 0.3, 0.8, 1.4.',
    expectedResults: 'Low temperature yields conservative repetitive text; higher temperature increases diversity.',
    interpretation: 'Hidden state tracks both current word spelling and phrase rhythm.',
    extensions: ['Carry hidden state `state` across generated steps for O(1) per-token generation'],
  },
  {
    id: 'proj-5',
    number: 5,
    title: 'Build a Stacked LSTM Model',
    difficulty: 'intermediate',
    problemStatement: 'Construct a 2-layer stacked LSTM with inter-layer dropout for hierarchical sequence modeling.',
    objectives: ['Understand how Layer 1 h_t^(1) feeds Layer 2 x_t^(2)', 'Apply dropout safely between layers'],
    dataset: 'Hourly Energy Load dataset.',
    prerequisites: ['Advanced LSTM', 'Training Lab'],
    architecture: 'Input(12, 1) -> LSTM(32, return_sequences=True) -> Dropout(0.2) -> LSTM(16) -> Dense(1).',
    steps: ['Configure Layer 1 to return full sequence (B, T, 32).', 'Apply Dropout(0.2).', 'Feed into Layer 2 returning final step (B, 16).', 'Project to scalar prediction.'],
    completeCode: `import torch, torch.nn as nn

class StackedLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1, hidden_size=24, num_layers=2, dropout=0.2, batch_first=True
        )
        self.head = nn.Linear(24, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])

m = StackedLSTM()
print("Total params:", sum(p.numel() for p in m.parameters()))
print("Sample output shape:", m(torch.randn(8, 12, 1)).shape)`,
    evaluation: 'Compare validation RMSE and parameter count against single-layer LSTM.',
    expectedResults: 'Total parameters = 7,417 (PyTorch bias_ih + bias_hh); output shape (8, 1).',
    interpretation: 'Note that PyTorch applies `dropout` strictly between stacked layers, preserving horizontal cell state.',
    extensions: ['Add residual skip connections between stacked LSTM layers'],
  },
  {
    id: 'proj-6',
    number: 6,
    title: 'Compare LSTM and GRU on the Same Dataset',
    difficulty: 'intermediate',
    problemStatement: 'Run a fair controlled benchmark comparing LSTM vs GRU with matched hidden units on the identical train/val split.',
    objectives: ['Control seed, learning rate, and window size', 'Compare parameter budget vs validation RMSE'],
    dataset: 'Temperature time series (140 hours).',
    prerequisites: ['Experiment 12', 'Comparative Architecture Lab'],
    architecture: 'Matched LSTM(16) vs GRU(16) with identical Linear(16, 1) head.',
    steps: ['Fix torch.manual_seed(42).', 'Train LSTM and record params + val RMSE.', 'Train GRU and record params + val RMSE.', 'Compare convergence curves.'],
    completeCode: `import torch, torch.nn as nn

for cell_cls in [nn.LSTM, nn.GRU]:
    torch.manual_seed(42)
    rnn = cell_cls(1, 16, batch_first=True)
    head = nn.Linear(16, 1)
    params = sum(p.numel() for p in rnn.parameters()) + sum(p.numel() for p in head.parameters())
    print(f"{cell_cls.__name__} total parameters: {params}")`,
    evaluation: 'Compare parameter efficiency (RMSE per 1,000 parameters) across both models.',
    expectedResults: 'LSTM has 1,233 params vs GRU’s 929 params (~25% fewer for GRU).',
    interpretation: 'Both achieve strong accuracy; GRU saves compute while LSTM retains an explicit separate cell state.',
    extensions: ['Repeat comparison across hidden_size = 8, 16, 32 in Training Lab'],
  },
  {
    id: 'proj-7',
    number: 7,
    title: 'Bidirectional LSTM Classifier',
    difficulty: 'advanced',
    problemStatement: 'Implement a Bidirectional LSTM that reads sequences both forward (1->T) and backward (T->1) before classification.',
    objectives: ['Verify 2*hidden_size output dimension', 'Explain why BiLSTM requires full sequence availability (non-causal)'],
    dataset: 'Synthetic sequence tagging / classification corpus.',
    prerequisites: ['Advanced LSTM', 'Project 3'],
    architecture: 'Embedding(100, 16) -> BiLSTM(24) -> Linear(48, 2).',
    steps: ['Set bidirectional=True.', 'Observe output shape (B, T, 48).', 'Concatenate final forward and backward states or pool across time.', 'Classify into 2 classes.'],
    completeCode: `import torch, torch.nn as nn

class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size=100, emb_dim=16, hidden_dim=24, num_classes=2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.bilstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        out, _ = self.bilstm(self.emb(x))
        pooled = out.mean(dim=1)  # combine both directions over all positions
        return self.fc(pooled)

model = BiLSTMClassifier()
print("Output logits shape:", model(torch.randint(0, 100, (5, 12))).shape)`,
    evaluation: 'Verify that Bidirectional doubles parameters and cannot be used for causal real-time future forecasting.',
    expectedResults: 'Output shape (5, 2).',
    interpretation: 'BiLSTM shines on full-sentence NLP, DNA, and offline audio, but violates causality if applied directly to future time-series steps!',
    extensions: ['Replace mean pooling with concatenated [h_forward_last; h_backward_first]'],
  },
];

export interface PythonCurriculumTopic {
  id: string;
  order: number;
  title: string;
  explanation: string;
  guidedSteps: Array<{ line: string; note: string }>;
  practicePrompt: string;
  starterCode: string;
  solutionCode: string;
  expectedPreviewOutput: string;
}

export const PYTHON_CURRICULUM: PythonCurriculumTopic[] = [
  {
    id: 'py-1',
    order: 1,
    title: '1. Python Fundamentals for ML',
    explanation: 'Lists, comprehensions, and clean vector helper functions form the foundation of sequence preprocessing.',
    guidedSteps: [
      { line: 'seq = [12.0, 15.5, 19.0, 22.5]', note: 'Create a 4-step numeric observation sequence.' },
      { line: 'diffs = [seq[i+1] - seq[i] for i in range(len(seq)-1)]', note: 'Compute first-order differences with a list comprehension.' },
      { line: 'print("Step deltas:", diffs)', note: 'Display rate of change per time step.' },
    ],
    practicePrompt: 'Compute the mean of `seq` without importing any library.',
    starterCode: `seq = [12.0, 15.5, 19.0, 22.5]\n# TODO: compute and print the mean\n`,
    solutionCode: `seq = [12.0, 15.5, 19.0, 22.5]\nmean_val = sum(seq) / len(seq)\nprint("Mean:", mean_val)`,
    expectedPreviewOutput: 'Mean: 17.25',
  },
  {
    id: 'py-2',
    order: 2,
    title: '2. NumPy Arrays & Shapes',
    explanation: 'NumPy ndarrays represent vectors, matrices, and 3D sequence batches efficiently.',
    guidedSteps: [
      { line: 'import numpy as np', note: 'Import NumPy using standard alias np.' },
      { line: 'x = np.array([[0.8, -0.4], [0.2, 0.9]])', note: 'Create a 2-step sequence with 2 features per step -> shape (2, 2).' },
      { line: 'print("Shape:", x.shape, "Dtype:", x.dtype)', note: 'Inspect array dimensions and numeric precision.' },
    ],
    practicePrompt: 'Reshape a 1D array of 12 numbers into (2, 3, 2) representing (batch=2, time=3, features=2).',
    starterCode: `import numpy as np\narr = np.arange(12, dtype=float)\n# Reshape to (2, 3, 2) and print shape\n`,
    solutionCode: `import numpy as np\narr = np.arange(12, dtype=float)\ntensor = arr.reshape(2, 3, 2)\nprint("Shape:", tensor.shape)\nprint(tensor)`,
    expectedPreviewOutput: 'Shape: (2, 3, 2)',
  },
  {
    id: 'py-3',
    order: 3,
    title: '3. Matrix Operations & Activations',
    explanation: 'Every LSTM gate computes W @ z + b followed by element-wise sigmoid or tanh.',
    guidedSteps: [
      { line: 'import numpy as np', note: 'Import NumPy.' },
      { line: 'z = np.array([0.4, 0.8])  # [h_prev; x_t]', note: 'Concatenated input vector of length 2.' },
      { line: 'W_f = np.array([[0.5, 0.7]]); b_f = np.array([0.2])', note: 'Canonical Forget Gate weights & bias.' },
      { line: 'a_f = W_f @ z + b_f', note: 'Affine pre-activation using @ matrix multiply.' },
      { line: 'f_t = 1.0 / (1.0 + np.exp(-a_f))', note: 'Apply sigmoid activation.' },
      { line: 'print("a_f:", np.round(a_f, 4), "f_t:", np.round(f_t, 4))', note: 'Print exact Forget Gate value.' },
    ],
    practicePrompt: 'Compute the Input Gate i_t for W_i=[[0.6, 0.9]], b_i=[-0.1], z=[0.4, 0.8].',
    starterCode: `import numpy as np\nz = np.array([0.4, 0.8])\n# Compute a_i and i_t = sigmoid(a_i)\n`,
    solutionCode: `import numpy as np\nz = np.array([0.4, 0.8])\na_i = np.array([[0.6, 0.9]]) @ z + np.array([-0.1])\ni_t = 1.0 / (1.0 + np.exp(-a_i))\nprint("a_i:", np.round(a_i, 4), "i_t:", np.round(i_t, 4))`,
    expectedPreviewOutput: 'a_i: [0.86] i_t: [0.7027]',
  },
  {
    id: 'py-4',
    order: 4,
    title: '4. Pandas Time-Series Datasets',
    explanation: 'Pandas DataFrames clean timestamps, inspect missing values, and extract sequence columns.',
    guidedSteps: [
      { line: 'import pandas as pd', note: 'Import Pandas.' },
      { line: 'df = pd.DataFrame({"hour": [0,1,2,3], "temp": [18.2, None, 20.4, 21.8]})', note: 'Construct sample DataFrame with a missing value.' },
      { line: 'df["temp"] = df["temp"].interpolate()', note: 'Interpolate missing sensor readings cleanly.' },
      { line: 'print(df)', note: 'Verify cleaned sequence.' },
    ],
    practicePrompt: 'Interpolate a missing value in a 5-row DataFrame and compute its rolling 2-step mean.',
    starterCode: `import pandas as pd\ndf = pd.DataFrame({"load": [50.0, None, 60.0, 70.0, 65.0]})\n# Interpolate and compute rolling(2).mean()\n`,
    solutionCode: `import pandas as pd\ndf = pd.DataFrame({"load": [50.0, None, 60.0, 70.0, 65.0]})\ndf["load"] = df["load"].interpolate()\ndf["roll2"] = df["load"].rolling(2).mean()\nprint(df)`,
    expectedPreviewOutput: '5 rows with interpolated 55.0 and rolling mean',
  },
  {
    id: 'py-5',
    order: 5,
    title: '5. Data Summary & ASCII/Numeric Visualization',
    explanation: 'Inspecting sequence min, max, mean, and distribution prevents scaling surprises.',
    guidedSteps: [
      { line: 'import numpy as np', note: 'Import NumPy.' },
      { line: 's = np.sin(np.linspace(0, 2*np.pi, 12))', note: 'Generate a 12-point wave.' },
      { line: 'print(f"min={s.min():.3f}, max={s.max():.3f}, std={s.std():.3f}")', note: 'Print summary statistics.' },
    ],
    practicePrompt: 'Print normalized bar lengths for 8 sine samples.',
    starterCode: `import numpy as np\ns = np.sin(np.linspace(0, np.pi, 8))\nfor i, v in enumerate(s): print(f"t={i}: {v:.3f}")\n`,
    solutionCode: `import numpy as np\ns = np.sin(np.linspace(0, np.pi, 8))\nfor i, v in enumerate(s):\n    print(f"t={i}: {v:.3f} | " + "#" * int(v * 20))`,
    expectedPreviewOutput: 't=0..7 harmonic profile',
  },
  {
    id: 'py-6',
    order: 6,
    title: '6. Sequential Data Preparation',
    explanation: 'Ensure timestamps are sorted chronologically and missing ticks are handled before windowing.',
    guidedSteps: [
      { line: 'import numpy as np', note: 'Import NumPy.' },
      { line: 'raw = np.array([10.0, 12.0, 15.0, 19.0, 24.0, 30.0])', note: 'Ordered 1D observations.' },
      { line: 'print("Length:", len(raw), "Monotonic:", np.all(np.diff(raw) > 0))', note: 'Check temporal monotonicity.' },
    ],
    practicePrompt: 'Verify whether an array is strictly increasing.',
    starterCode: `import numpy as np\nraw = np.array([1.0, 2.5, 4.0, 3.8, 5.2])\n`,
    solutionCode: `import numpy as np\nraw = np.array([1.0, 2.5, 4.0, 3.8, 5.2])\nprint("Increasing:", bool(np.all(np.diff(raw) > 0)))`,
    expectedPreviewOutput: 'Increasing: False',
  },
  {
    id: 'py-7',
    order: 7,
    title: '7. Sliding Window Generation',
    explanation: 'Convert a 1D time series into (N, T, 1) input windows and (N,) next-step targets.',
    guidedSteps: [
      { line: 'import numpy as np', note: 'Import NumPy.' },
      { line: 'def create_windows(series, T):', note: 'Define reusable sliding-window helper.' },
      { line: '    X = np.array([series[i:i+T] for i in range(len(series)-T)])', note: 'Slice T consecutive inputs.' },
      { line: '    y = np.array([series[i+T] for i in range(len(series)-T)])', note: 'Target is the immediate next value.' },
      { line: '    return X[..., None], y', note: 'Add feature axis -> shape (N, T, 1).' },
      { line: 'X, y = create_windows(np.arange(10.0), 3)\nprint("X:", X.shape, "y:", y.shape)', note: 'Inspect shapes.' },
    ],
    practicePrompt: 'Generate windows of length T=4 from np.arange(12.0) and print the first window and target.',
    starterCode: `import numpy as np\ns = np.arange(12.0)\n# Create T=4 windows\n`,
    solutionCode: `import numpy as np\ns = np.arange(12.0)\nX = np.array([s[i:i+4] for i in range(len(s)-4)])[..., None]\ny = np.array([s[i+4] for i in range(len(s)-4)])\nprint("X shape:", X.shape, "First X:", X[0].ravel(), "First y:", y[0])`,
    expectedPreviewOutput: 'X shape: (8, 4, 1) First X: [0. 1. 2. 3.] First y: 4.0',
  },
  {
    id: 'py-8',
    order: 8,
    title: '8. Feature Scaling Without Leakage',
    explanation: 'Fit scalers strictly on training indices, then apply to validation/test splits.',
    guidedSteps: [
      { line: 'import numpy as np\nfrom sklearn.preprocessing import MinMaxScaler', note: 'Import MinMaxScaler.' },
      { line: 'train = np.array([[10.], [20.], [30.]]); test = np.array([[35.]])', note: 'Separate splits.' },
      { line: 'scaler = MinMaxScaler(feature_range=(-1, 1)).fit(train)', note: 'Fit ONLY on train!' },
      { line: 'print("Scaled test:", scaler.transform(test).ravel())', note: 'Transform test with training bounds.' },
    ],
    practicePrompt: 'Use StandardScaler on train=[10, 20, 30] and transform test=[40].',
    starterCode: `import numpy as np\nfrom sklearn.preprocessing import StandardScaler\n`,
    solutionCode: `import numpy as np\nfrom sklearn.preprocessing import StandardScaler\nsc = StandardScaler().fit(np.array([[10.],[20.],[30.]]))\nprint("Test z-score:", sc.transform(np.array([[40.]])).ravel())`,
    expectedPreviewOutput: 'Test z-score: [2.44948974]',
  },
  {
    id: 'py-9',
    order: 9,
    title: '9. Chronological Train-Test Splitting',
    explanation: 'Time series must split chronologically (past -> train, future -> test), never randomly shuffled.',
    guidedSteps: [
      { line: 'import numpy as np', note: 'Import NumPy.' },
      { line: 'data = np.arange(100)', note: '100 ordered steps.' },
      { line: 'split = int(len(data) * 0.8)', note: '80% chronological cutoff.' },
      { line: 'train, test = data[:split], data[split:]', note: 'Slice cleanly without shuffling.' },
      { line: 'print(len(train), len(test), "last train:", train[-1], "first test:", test[0])', note: 'Verify zero temporal overlap.' },
    ],
    practicePrompt: 'Split 60 points into 70% train, 15% val, 15% test.',
    starterCode: `import numpy as np\nd = np.arange(60)\n# Split 70/15/15 chronologically\n`,
    solutionCode: `import numpy as np\nd = np.arange(60)\ntr, va, te = d[:42], d[42:51], d[51:]\nprint(len(tr), len(va), len(te))`,
    expectedPreviewOutput: '42 9 9',
  },
  {
    id: 'py-10',
    order: 10,
    title: '10. Building an LSTM with Keras (Reference)',
    explanation: 'Keras provides concise Sequential syntax with layers.LSTM(units, return_sequences=...).',
    guidedSteps: [
      { line: '# Keras reference architecture (inspect parameter shape)', note: 'Keras uses (batch, seq_len, features) by default.' },
      { line: '# model = keras.Sequential([keras.layers.Input((10, 1)), keras.layers.LSTM(16), keras.layers.Dense(1)])', note: '16 hidden units -> 1,152 LSTM weights + 17 Dense params.' },
      { line: 'H, D = 16, 1\nprint("Keras LSTM params:", 4 * H * (H + D + 1))', note: 'Verify exact parameter formula.' },
    ],
    practicePrompt: 'Compute parameter count for Keras LSTM(32) taking 3 features followed by Dense(2).',
    starterCode: `H, D, O = 32, 3, 2\n# Compute LSTM + Dense parameter count\n`,
    solutionCode: `H, D, O = 32, 3, 2\nlstm_p = 4 * H * (H + D + 1)\ndense_p = H * O + O\nprint("Total:", lstm_p + dense_p)`,
    expectedPreviewOutput: 'Total: 4674',
  },
  {
    id: 'py-11',
    order: 11,
    title: '11. Building an LSTM with PyTorch',
    explanation: 'PyTorch nn.LSTM is executable right here in our isolated Python sandbox!',
    guidedSteps: [
      { line: 'import torch, torch.nn as nn', note: 'Import PyTorch.' },
      { line: 'lstm = nn.LSTM(input_size=2, hidden_size=4, batch_first=True)', note: 'Define LSTM layer.' },
      { line: 'x = torch.randn(3, 5, 2)  # batch=3, T=5, D=2', note: 'Create batch of 3 sequences.' },
      { line: 'out, (h_n, c_n) = lstm(x)', note: 'Run forward pass.' },
      { line: 'print("out:", out.shape, "h_n:", h_n.shape, "c_n:", c_n.shape)', note: 'Inspect all three returned tensors.' },
    ],
    practicePrompt: 'Create a 2-layer PyTorch LSTM with input_size=3, hidden_size=8 and print total parameter count.',
    starterCode: `import torch.nn as nn\n# Define 2-layer LSTM and count parameters\n`,
    solutionCode: `import torch.nn as nn\nm = nn.LSTM(3, 8, num_layers=2, batch_first=True)\nprint("Params:", sum(p.numel() for p in m.parameters()))`,
    expectedPreviewOutput: 'Params: 992',
  },
  {
    id: 'py-12',
    order: 12,
    title: '12. Model Loss & Optimizer Setup',
    explanation: 'Pair nn.MSELoss() with torch.optim.Adam(model.parameters(), lr=0.01) for stable training.',
    guidedSteps: [
      { line: 'import torch, torch.nn as nn', note: 'Import PyTorch.' },
      { line: 'model = nn.LSTM(1, 8, batch_first=True)', note: 'Sample model.' },
      { line: 'opt = torch.optim.Adam(model.parameters(), lr=0.01)', note: 'Configure Adam optimizer.' },
      { line: 'criterion = nn.MSELoss()', note: 'Define MSE loss.' },
      { line: 'print("Optimizer:", type(opt).__name__, "Loss:", type(criterion).__name__)', note: 'Confirm setup.' },
    ],
    practicePrompt: 'Compute MSELoss between preds=[1.0, 2.0] and targets=[1.5, 1.0].',
    starterCode: `import torch, torch.nn as nn\n`,
    solutionCode: `import torch, torch.nn as nn\nloss = nn.MSELoss()(torch.tensor([1.0, 2.0]), torch.tensor([1.5, 1.0]))\nprint("MSE:", float(loss))`,
    expectedPreviewOutput: 'MSE: 0.625',
  },
  {
    id: 'py-13',
    order: 13,
    title: '13. Training Loop in PyTorch',
    explanation: 'Execute zero_grad() -> forward -> loss -> backward() -> clip_grad_norm_() -> step() in real PyTorch.',
    guidedSteps: [
      { line: 'import torch, torch.nn as nn', note: 'Import PyTorch.' },
      { line: 'torch.manual_seed(0)\nX = torch.sin(torch.linspace(0, 6, 40)).unfold(0, 5, 1)[:-1].unsqueeze(-1)', note: 'Create 5-step sliding windows.' },
      { line: 'y = torch.sin(torch.linspace(0, 6, 40))[5:]', note: 'Next-step targets.' },
      { line: 'lstm = nn.LSTM(1, 8, batch_first=True); fc = nn.Linear(8, 1)', note: 'LSTM + Dense head.' },
      { line: 'opt = torch.optim.Adam(list(lstm.parameters())+list(fc.parameters()), lr=0.03)', note: 'Joint optimizer.' },
      { line: 'for ep in range(25):\n    opt.zero_grad()\n    out, _ = lstm(X)\n    loss = nn.MSELoss()(fc(out[:,-1,:]).squeeze(), y)\n    loss.backward()\n    torch.nn.utils.clip_grad_norm_(lstm.parameters(), 2.0)\n    opt.step()\n    if ep in (0, 12, 24): print(f"Epoch {ep+1}: loss={loss.item():.5f}")', note: 'Run 25 real epochs!' },
    ],
    practicePrompt: 'Run the guided training loop and observe loss decreasing across epochs.',
    starterCode: `import torch, torch.nn as nn\ntorch.manual_seed(0)\nX = torch.randn(16, 4, 1); y = X.sum(dim=1).squeeze()\nlstm = nn.LSTM(1, 8, batch_first=True); fc = nn.Linear(8, 1)\nopt = torch.optim.Adam(list(lstm.parameters())+list(fc.parameters()), lr=0.05)\nfor ep in range(20):\n    opt.zero_grad(); out, _ = lstm(X)\n    loss = nn.MSELoss()(fc(out[:,-1,:]).squeeze(), y)\n    loss.backward(); opt.step()\nprint("Final loss:", round(float(loss), 5))`,
    solutionCode: `import torch, torch.nn as nn\ntorch.manual_seed(0)\nX = torch.randn(16, 4, 1); y = X.sum(dim=1).squeeze()\nlstm = nn.LSTM(1, 8, batch_first=True); fc = nn.Linear(8, 1)\nopt = torch.optim.Adam(list(lstm.parameters())+list(fc.parameters()), lr=0.05)\nfor ep in range(20):\n    opt.zero_grad(); out, _ = lstm(X)\n    loss = nn.MSELoss()(fc(out[:,-1,:]).squeeze(), y)\n    loss.backward(); opt.step()\nprint("Final loss:", round(float(loss), 5))`,
    expectedPreviewOutput: 'Epoch 1 -> Epoch 25 loss decreasing smoothly',
  },
  {
    id: 'py-14',
    order: 14,
    title: '14. Loss Monitoring & Early Stopping',
    explanation: 'Track the best validation loss across epochs to prevent overfitting.',
    guidedSteps: [
      { line: 'val_losses = [0.42, 0.25, 0.14, 0.09, 0.10, 0.12]', note: 'Sample validation loss curve.' },
      { line: 'best_epoch = val_losses.index(min(val_losses)) + 1', note: 'Locate lowest validation loss.' },
      { line: 'print(f"Best epoch={best_epoch}, best val_loss={min(val_losses)}")', note: 'Stop or restore checkpoint at epoch 4.' },
    ],
    practicePrompt: 'Write a patience=2 early-stopping check over `val_losses = [0.5, 0.3, 0.2, 0.21, 0.22, 0.25]`.',
    starterCode: `val_losses = [0.5, 0.3, 0.2, 0.21, 0.22, 0.25]\n`,
    solutionCode: `val_losses = [0.5, 0.3, 0.2, 0.21, 0.22, 0.25]\nbest, wait = float('inf'), 0\nfor ep, v in enumerate(val_losses, 1):\n    if v < best: best, wait = v, 0\n    else: wait += 1\n    if wait >= 2: print(f"Early stop at epoch {ep}, best={best}"); break`,
    expectedPreviewOutput: 'Early stop at epoch 5, best=0.2',
  },
  {
    id: 'py-15',
    order: 15,
    title: '15. Model Evaluation Metrics (MAE, RMSE, R²)',
    explanation: 'Compute regression metrics with scikit-learn on actual vs predicted arrays.',
    guidedSteps: [
      { line: 'import numpy as np\nfrom sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score', note: 'Import sklearn metrics.' },
      { line: 'y_true = np.array([10.0, 12.0, 15.0, 14.0])', note: 'Ground truth.' },
      { line: 'y_pred = np.array([10.3, 11.6, 14.8, 14.4])', note: 'Model predictions.' },
      { line: 'print("MAE:", round(mean_absolute_error(y_true, y_pred), 4))', note: 'Mean Absolute Error.' },
      { line: 'print("RMSE:", round(np.sqrt(mean_squared_error(y_true, y_pred)), 4))', note: 'Root Mean Squared Error.' },
      { line: 'print("R2:", round(r2_score(y_true, y_pred), 4))', note: 'Coefficient of determination.' },
    ],
    practicePrompt: 'Calculate MAE, RMSE, and R² for y_true=[2,4,6,8], y_pred=[2.1,3.8,6.2,7.9].',
    starterCode: `import numpy as np\nfrom sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n`,
    solutionCode: `import numpy as np\nfrom sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\ny_t = [2,4,6,8]; y_p = [2.1,3.8,6.2,7.9]\nprint("MAE:", mean_absolute_error(y_t, y_p), "RMSE:", np.sqrt(mean_squared_error(y_t, y_p)), "R2:", r2_score(y_t, y_p))`,
    expectedPreviewOutput: 'MAE: 0.15 RMSE: 0.1581 R2: 0.995',
  },
  {
    id: 'py-16',
    order: 16,
    title: '16. Inference & Multi-Step Prediction',
    explanation: 'Run model.eval() with torch.no_grad() to generate next-step or autoregressive predictions.',
    guidedSteps: [
      { line: 'import torch, torch.nn as nn', note: 'Import PyTorch.' },
      { line: 'lstm = nn.LSTM(1, 6, batch_first=True); fc = nn.Linear(6, 1)', note: 'Define model.' },
      { line: 'lstm.eval()\nwith torch.no_grad():\n    window = torch.tensor([[[0.1], [0.2], [0.3], [0.4]]])\n    out, _ = lstm(window)\n    pred = fc(out[:, -1, :])', note: 'Inference with no_grad().' },
      { line: 'print("Next prediction:", float(pred[0, 0]))', note: 'Print scalar forecast.' },
    ],
    practicePrompt: 'Roll forward 3 autoregressive steps by appending each predicted scalar back to the window.',
    starterCode: `import torch, torch.nn as nn\ntorch.manual_seed(1)\nlstm = nn.LSTM(1, 4, batch_first=True); fc = nn.Linear(4, 1)\nw = [0.2, 0.4, 0.6]\n# Autoregress 3 steps\n`,
    solutionCode: `import torch, torch.nn as nn\ntorch.manual_seed(1)\nlstm = nn.LSTM(1, 4, batch_first=True); fc = nn.Linear(4, 1)\nw = [0.2, 0.4, 0.6]\nwith torch.no_grad():\n    for step in range(3):\n        x = torch.tensor(w[-3:]).view(1, 3, 1)\n        out, _ = lstm(x)\n        nxt = float(fc(out[:,-1,:])[0,0])\n        w.append(round(nxt, 4))\nprint("Rollout:", w)`,
    expectedPreviewOutput: 'Rollout list with 3 appended predictions',
  },
  {
    id: 'py-17',
    order: 17,
    title: '17. Residual Error Analysis',
    explanation: 'Inspecting residuals (y_pred - y_true) reveals systematic bias or lag.',
    guidedSteps: [
      { line: 'import numpy as np', note: 'Import NumPy.' },
      { line: 'y_true = np.array([20.0, 22.0, 25.0, 21.0])', note: 'True observations.' },
      { line: 'y_pred = np.array([19.5, 21.8, 24.4, 21.6])', note: 'Predicted observations.' },
      { line: 'res = y_pred - y_true', note: 'Compute residual vector.' },
      { line: 'print("Residuals:", res, "Mean bias:", res.mean())', note: 'Mean near 0 indicates unbiased forecasts.' },
    ],
    practicePrompt: 'Compute residuals and identify the worst-predicted time index.',
    starterCode: `import numpy as np\ny_t = np.array([10., 12., 18., 15.]); y_p = np.array([10.2, 11.7, 16.5, 15.1])\n`,
    solutionCode: `import numpy as np\ny_t = np.array([10., 12., 18., 15.]); y_p = np.array([10.2, 11.7, 16.5, 15.1])\nres = y_p - y_t\nprint("Residuals:", res, "Max abs err idx:", int(np.argmax(np.abs(res))))`,
    expectedPreviewOutput: 'Max abs err idx: 2',
  },
  {
    id: 'py-18',
    order: 18,
    title: '18. Saving & Exporting Model State (JSON / Weights)',
    explanation: 'Export learned weights cleanly using state_dict() (PyTorch) or model.save() (Keras).',
    guidedSteps: [
      { line: 'import torch, torch.nn as nn, json', note: 'Import PyTorch & json.' },
      { line: 'lstm = nn.LSTM(1, 4, batch_first=True)', note: 'Sample model.' },
      { line: 'shapes = {k: list(v.shape) for k, v in lstm.state_dict().items()}', note: 'Inspect state_dict keys and tensor shapes.' },
      { line: 'print(json.dumps(shapes, indent=2))', note: 'Display serializable checkpoint metadata.' },
    ],
    practicePrompt: 'Count total saved float parameters inside `lstm.state_dict()`.',
    starterCode: `import torch.nn as nn\nlstm = nn.LSTM(2, 6, batch_first=True)\n`,
    solutionCode: `import torch.nn as nn\nlstm = nn.LSTM(2, 6, batch_first=True)\nfor k, v in lstm.state_dict().items(): print(k, list(v.shape), v.numel())`,
    expectedPreviewOutput: 'weight_ih_l0 [24, 2], weight_hh_l0 [24, 6], bias_ih_l0 [24], bias_hh_l0 [24]',
  },
];
