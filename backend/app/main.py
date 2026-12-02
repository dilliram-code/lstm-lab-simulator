"""FastAPI backend for LSTM Virtual Lab."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.math_engine import lstm_step_numpy
from app.sandbox import SandboxSecurityError, execute_python_sandboxed
from app.storage import load_user_state, save_user_state
from app.trainer import (
    build_synthetic_dataset,
    run_sentiment_lstm,
    run_text_generation_lstm,
    train_sequence_model,
)

app = FastAPI(title="LSTM Virtual Lab API", version="1.0.0")

_default_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
_env_origins = [
    o.strip()
    for o in os.environ.get("ALLOWED_ORIGINS", "").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_origins + _env_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LSTMStepRequest(BaseModel):
    x_t: list[float]
    h_prev: list[float]
    C_prev: list[float]
    W_f: list[list[float]]
    b_f: list[float]
    W_i: list[list[float]]
    b_i: list[float]
    W_C: list[list[float]]
    b_C: list[float]
    W_o: list[list[float]]
    b_o: list[float]


class TrainRequest(BaseModel):
    dataset: Literal["sine_wave", "temperature", "energy", "stock_synthetic", "custom"] = "sine_wave"
    customSeries: list[float] | None = None
    sequenceLength: int = Field(8, ge=2, le=30)
    hiddenUnits: int = Field(16, ge=2, le=64)
    numLayers: int = Field(1, ge=1, le=4)
    epochs: int = Field(30, ge=1, le=120)
    batchSize: int = Field(16, ge=1, le=64)
    learningRate: float = Field(0.01, gt=0.0, le=1.0)
    dropout: float = Field(0.0, ge=0.0, le=0.5)
    optimizer: Literal["adam", "sgd", "rmsprop"] = "adam"
    lossFn: Literal["mse", "mae"] = "mse"
    architecture: Literal["lstm", "gru", "rnn", "stacked_lstm", "bilstm"] = "lstm"


class SandboxRequest(BaseModel):
    code: str


class SentimentRequest(BaseModel):
    sentence: str = Field(..., min_length=1, max_length=300)


class TextGenRequest(BaseModel):
    corpus: str = Field(..., min_length=20, max_length=4000)
    seedText: str = ""
    generateLen: int = Field(40, ge=5, le=100)


class UserStatePayload(BaseModel):
    state: dict


@app.get("/api/health")
def health():
    import numpy as np
    import pandas as pd
    import sklearn
    import torch

    return {
        "status": "ok",
        "engines": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "storage": "sqlite",
        "sandbox": "ast_subprocess",
    }


@app.post("/api/math/lstm-step")
def api_lstm_step(req: LSTMStepRequest):
    try:
        return lstm_step_numpy(
            x_t=req.x_t,
            h_prev=req.h_prev,
            c_prev=req.C_prev,
            W_f=req.W_f,
            b_f=req.b_f,
            W_i=req.W_i,
            b_i=req.b_i,
            W_c=req.W_C,
            b_c=req.b_C,
            W_o=req.W_o,
            b_o=req.b_o,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/train")
def api_train(req: TrainRequest):
    try:
        series = (
            req.customSeries
            if req.dataset == "custom" and req.customSeries
            else build_synthetic_dataset(req.dataset, length=140)
        )
        return train_sequence_model(
            series=series,
            sequence_length=req.sequenceLength,
            hidden_units=req.hiddenUnits,
            num_layers=req.numLayers,
            epochs=req.epochs,
            batch_size=req.batchSize,
            learning_rate=req.learningRate,
            dropout=req.dropout,
            optimizer_name=req.optimizer,
            loss_name=req.lossFn,
            architecture=req.architecture,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/train/sentiment")
def api_sentiment(req: SentimentRequest):
    try:
        return run_sentiment_lstm(req.sentence)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/train/textgen")
def api_textgen(req: TextGenRequest):
    try:
        return run_text_generation_lstm(req.corpus, req.seedText, req.generateLen)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/sandbox/execute")
def api_sandbox(req: SandboxRequest):
    try:
        return execute_python_sandboxed(req.code)
    except SandboxSecurityError as exc:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"Sandbox Policy Blocked Execution: {exc}",
            "exitCode": -2,
            "sandboxed": True,
        }


@app.get("/api/state/{user_id}")
def api_get_state(user_id: str):
    if not user_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid user_id")
    res = load_user_state(user_id)
    if res is None:
        return {"state": None, "updatedAt": None}
    return res


@app.put("/api/state/{user_id}")
def api_put_state(user_id: str, payload: UserStatePayload):
    if not user_id.replace("-", "").replace("_", "").isalnum():
        raise HTTPException(status_code=400, detail="Invalid user_id")
    updated = save_user_state(user_id, payload.state)
    return {"saved": True, "updatedAt": updated}


# Serve built frontend assets when deployed as a unified single service (e.g. Render Docker Blueprint)
_dist_env = os.environ.get("FRONTEND_DIST_DIR")
FRONTEND_DIST = (
    Path(_dist_env).resolve()
    if _dist_env
    else (Path(__file__).resolve().parent.parent.parent / "frontend" / "dist").resolve()
)

if (FRONTEND_DIST / "index.html").is_file():
    _assets_dir = FRONTEND_DIST / "assets"
    if _assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/") or full_path == "api":
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = (FRONTEND_DIST / full_path).resolve()
        if full_path and candidate.is_relative_to(FRONTEND_DIST) and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
