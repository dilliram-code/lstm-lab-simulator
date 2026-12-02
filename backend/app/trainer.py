"""Real PyTorch sequence model training, sentiment analysis, and text generation."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def build_synthetic_dataset(kind: str, length: int = 140) -> list[float]:
    values: list[float] = []
    for i in range(length):
        if kind == "sine_wave":
            values.append(float(math.sin(i * 0.28) * 0.75 + math.cos(i * 0.11) * 0.25))
        elif kind == "temperature":
            val = (
                20.0
                + 6.0 * math.sin((i / 24.0) * 2.0 * math.pi)
                + 2.5 * math.sin(i * 0.08)
                + 0.6 * math.cos(i * 0.9)
            )
            values.append(round(val, 4))
        elif kind == "energy":
            phase = ((i % 24) / 24.0) * 2.0 * math.pi
            val = (
                55.0
                + 22.0 * math.sin(phase - 1.2)
                + 12.0 * math.sin(2.0 * phase)
                + 3.0 * math.sin(i * 0.17)
            )
            values.append(round(val, 4))
        else:
            prev = 100.0 if i == 0 else values[i - 1]
            step = math.sin(i * 0.43) * 1.4 + math.cos(i * 0.19) * 0.9 + 0.12
            values.append(round(prev + step, 4))
    return values


class SequenceRegressor(nn.Module):
    def __init__(
        self,
        arch: Literal["lstm", "gru", "rnn", "stacked_lstm", "bilstm"],
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ):
        super().__init__()
        eff_layers = max(2, num_layers) if arch == "stacked_lstm" else num_layers
        eff_dropout = dropout if eff_layers > 1 else 0.0
        bidirectional = arch == "bilstm"

        if arch == "gru":
            self.rnn = nn.GRU(
                1, hidden_size, num_layers=eff_layers, batch_first=True, dropout=eff_dropout
            )
        elif arch == "rnn":
            self.rnn = nn.RNN(
                1, hidden_size, num_layers=eff_layers, batch_first=True, dropout=eff_dropout
            )
        else:
            self.rnn = nn.LSTM(
                1,
                hidden_size,
                num_layers=eff_layers,
                batch_first=True,
                dropout=eff_dropout,
                bidirectional=bidirectional,
            )

        out_dim = hidden_size * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(out_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        last = self.drop(out[:, -1, :])
        return self.fc(last).squeeze(-1)


def train_sequence_model(
    series: list[float],
    sequence_length: int = 8,
    hidden_units: int = 16,
    num_layers: int = 1,
    epochs: int = 30,
    batch_size: int = 16,
    learning_rate: float = 0.01,
    dropout: float = 0.0,
    optimizer_name: Literal["adam", "sgd", "rmsprop"] = "adam",
    loss_name: Literal["mse", "mae"] = "mse",
    architecture: Literal["lstm", "gru", "rnn", "stacked_lstm", "bilstm"] = "lstm",
) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)

    arr = np.asarray(series, dtype=np.float32)
    split_idx = max(sequence_length + 4, int(len(arr) * 0.75))
    train_raw = arr[:split_idx]
    min_v = float(np.min(train_raw))
    max_v = float(np.max(train_raw))
    span = max(max_v - min_v, 1e-6)

    def norm(v: np.ndarray) -> np.ndarray:
        return ((v - min_v) / span) * 2.0 - 1.0

    def denorm(v: np.ndarray) -> np.ndarray:
        return ((v + 1.0) / 2.0) * span + min_v

    norm_arr = norm(arr)

    def make_windows(start: int, end: int):
        xs, ys = [], []
        for i in range(start, end - sequence_length):
            xs.append(norm_arr[i : i + sequence_length].reshape(-1, 1))
            ys.append(norm_arr[i + sequence_length])
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)

    X_train, y_train = make_windows(0, split_idx)
    X_val, y_val = make_windows(max(0, split_idx - sequence_length), len(norm_arr))

    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Dataset too short for the requested sequence_length.")

    model = SequenceRegressor(
        arch=architecture,
        hidden_size=min(max(hidden_units, 2), 64),
        num_layers=min(max(num_layers, 1), 4),
        dropout=min(max(dropout, 0.0), 0.5),
    )

    if optimizer_name == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    elif optimizer_name == "rmsprop":
        opt = torch.optim.RMSprop(model.parameters(), lr=learning_rate)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=learning_rate)

    criterion = nn.L1Loss() if loss_name == "mae" else nn.MSELoss()

    X_tr_t = torch.from_numpy(X_train)
    y_tr_t = torch.from_numpy(y_train)
    X_va_t = torch.from_numpy(X_val)
    y_va_t = torch.from_numpy(y_val)

    eff_epochs = min(max(epochs, 1), 120)
    eff_batch = min(max(batch_size, 1), len(X_train))
    history = []

    for ep in range(1, eff_epochs + 1):
        model.train()
        perm = torch.randperm(len(X_tr_t))
        for start in range(0, len(X_tr_t), eff_batch):
            idx = perm[start : start + eff_batch]
            opt.zero_grad()
            preds = model(X_tr_t[idx])
            loss = criterion(preds, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            tr_loss = float(criterion(model(X_tr_t), y_tr_t).item())
            va_loss = float(criterion(model(X_va_t), y_va_t).item())
        history.append({"epoch": ep, "trainLoss": round(tr_loss, 6), "valLoss": round(va_loss, 6)})

    model.eval()
    with torch.no_grad():
        tr_pred = denorm(model(X_tr_t).numpy()).tolist()
        va_pred = denorm(model(X_va_t).numpy()).tolist()

    tr_actual = denorm(y_train).tolist()
    va_actual = denorm(y_val).tolist()

    mae = float(mean_absolute_error(va_actual, va_pred))
    mse = float(mean_squared_error(va_actual, va_pred))
    rmse = float(math.sqrt(mse))
    r2 = float(r2_score(va_actual, va_pred))

    param_count = sum(p.numel() for p in model.parameters())

    return {
        "history": history,
        "trainPredictions": [round(v, 4) for v in tr_pred],
        "trainActuals": [round(v, 4) for v in tr_actual],
        "valPredictions": [round(v, 4) for v in va_pred],
        "valActuals": [round(v, 4) for v in va_actual],
        "metrics": {
            "mae": round(mae, 5),
            "mse": round(mse, 5),
            "rmse": round(rmse, 5),
            "r2": round(r2, 5),
        },
        "paramCount": param_count,
        "sourceLabel": f"Real PyTorch {architecture.upper()} Training (FastAPI + torch {torch.__version__})",
    }


def run_sentiment_lstm(sentence: str) -> dict:
    """Train a tiny PyTorch Embedding + LSTM on an educational corpus and analyze the given sentence."""
    torch.manual_seed(7)
    samples = [
        ("this model is accurate fast and deeply insightful", 1),
        ("i love how clearly the lstm remembers long sequences", 1),
        ("great architecture clean gradients and strong validation score", 1),
        ("wonderful visualization and intuitive gate control", 1),
        ("excellent performance on time series forecasting", 1),
        ("brilliant clarity and reliable predictions", 1),
        ("vanishing gradients ruined training and accuracy is terrible", 0),
        ("slow broken predictions and awful overfitting everywhere", 0),
        ("horrible loss explosion and unusable model output", 0),
        ("bad preprocessing caused severe leakage and poor results", 0),
        ("disappointing errors and unstable training curve", 0),
        ("confusing failure with weak validation performance", 0),
    ]

    def tokenize(text: str) -> list[str]:
        cleaned = "".join(ch.lower() if ch.isalpha() or ch.isspace() else " " for ch in text)
        return [w for w in cleaned.split() if w]

    vocab = {"<pad>": 0, "<unk>": 1}
    for s, _ in samples:
        for tok in tokenize(s):
            if tok not in vocab:
                vocab[tok] = len(vocab)

    class TinySentimentLSTM(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, 12, padding_idx=0)
            self.lstm = nn.LSTM(12, 16, batch_first=True)
            self.head = nn.Linear(16, 1)

        def forward(self, ids: torch.Tensor):
            e = self.emb(ids)
            out, _ = self.lstm(e)
            logits = self.head(out[:, -1, :]).squeeze(-1)
            return logits, out

    model = TinySentimentLSTM(len(vocab))
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    loss_fn = nn.BCEWithLogitsLoss()

    max_len = 10

    def encode(toks: list[str]) -> list[int]:
        ids = [vocab.get(t, 1) for t in toks[:max_len]]
        return ids + [0] * (max_len - len(ids))

    X = torch.tensor([encode(tokenize(s)) for s, _ in samples], dtype=torch.long)
    y = torch.tensor([float(lbl) for _, lbl in samples], dtype=torch.float32)

    for _ in range(45):
        opt.zero_grad()
        logits, _ = model(X)
        loss = loss_fn(logits, y)
        loss.backward()
        opt.step()

    tokens = tokenize(sentence) or ["<unk>"]
    ids = [vocab.get(t, 1) for t in tokens]
    inp = torch.tensor([ids], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        logits, hidden_seq = model(inp)
        prob = float(torch.sigmoid(logits[0]).item())
        step_norms = [round(float(torch.norm(hidden_seq[0, i]).item()), 4) for i in range(len(tokens))]

    return {
        "tokens": tokens,
        "tokenIds": ids,
        "vocabSize": len(vocab),
        "positiveProbability": round(prob, 4),
        "label": "Positive" if prob >= 0.5 else "Negative",
        "hiddenStateNorms": step_norms,
        "sourceLabel": "Real PyTorch Embedding + LSTM Sentiment Classifier",
    }


def run_text_generation_lstm(corpus: str, seed_text: str, generate_len: int = 40) -> dict:
    """Train a character-level PyTorch LSTM on the supplied corpus and generate next characters."""
    torch.manual_seed(11)
    text = corpus.strip()
    if len(text) < 20:
        raise ValueError("Corpus must contain at least 20 characters.")

    chars = sorted(list(set(text)))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}
    V = len(chars)

    seq_len = min(12, max(4, len(text) // 4))
    xs, ys = [], []
    for i in range(len(text) - seq_len):
        xs.append([c2i[ch] for ch in text[i : i + seq_len]])
        ys.append(c2i[text[i + seq_len]])

    X = torch.tensor(xs, dtype=torch.long)
    y = torch.tensor(ys, dtype=torch.long)

    class CharLSTM(nn.Module):
        def __init__(self, vocab_size: int):
            super().__init__()
            self.emb = nn.Embedding(vocab_size, 16)
            self.lstm = nn.LSTM(16, 32, batch_first=True)
            self.fc = nn.Linear(32, vocab_size)

        def forward(self, inp: torch.Tensor, state=None):
            out, st = self.lstm(self.emb(inp), state)
            return self.fc(out), st

    model = CharLSTM(V)
    opt = torch.optim.Adam(model.parameters(), lr=0.03)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(35):
        opt.zero_grad()
        logits, _ = model(X)
        loss = loss_fn(logits[:, -1, :], y)
        loss.backward()
        opt.step()

    clean_seed = "".join(c for c in seed_text if c in c2i) or text[:seq_len]
    context_ids = [c2i[c] for c in clean_seed[-seq_len:]]
    generated = clean_seed
    top_predictions = []

    model.eval()
    with torch.no_grad():
        for step in range(min(max(generate_len, 5), 100)):
            inp = torch.tensor([context_ids], dtype=torch.long)
            logits, _ = model(inp)
            probs = torch.softmax(logits[0, -1], dim=0)
            top_vals, top_idxs = torch.topk(probs, min(3, V))
            if step < 8:
                top_predictions.append(
                    [
                        {"char": i2c[int(idx)], "prob": round(float(val), 4)}
                        for val, idx in zip(top_vals, top_idxs)
                    ]
                )
            next_id = int(torch.argmax(probs).item())
            next_char = i2c[next_id]
            generated += next_char
            context_ids = (context_ids + [next_id])[-seq_len:]

    return {
        "vocab": chars,
        "vocabSize": V,
        "sequenceLength": seq_len,
        "seedUsed": clean_seed,
        "generatedText": generated,
        "firstStepTopProbs": top_predictions,
        "sourceLabel": "Real PyTorch Character-Level LSTM Generator",
    }
