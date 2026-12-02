# LSTM Virtual Lab

**Understand. Visualize. Experiment. Calculate. Build. Master.**

An interactive full-stack educational laboratory for Long Short-Term Memory (LSTM) neural networks.

## Architecture

- **`frontend/`**: React + TypeScript + Vite + Tailwind CSS v4 + KaTeX + Recharts + pure TypeScript numerical engine (`src/math/lstmEngine.ts`).
- **`backend/`**: FastAPI + PyTorch + NumPy + Pandas + scikit-learn + SQLite persistence + AST-validated isolated Python sandbox.

## Deploy to Render (Single Blueprint)

This repository includes a unified [render.yaml](render.yaml) Blueprint and multi-stage [Dockerfile](Dockerfile) that builds the React frontend and serves it alongside the FastAPI + CPU-PyTorch backend from a single URL:

1. In Render Dashboard, click **New +** → **Blueprint**.
2. Connect `https://github.com/dilliram-code/lstm-lab-simulator.git` (`main` branch).
3. Render reads `render.yaml` automatically (`lstm-virtual-lab`, health check `/api/health`).
4. *(Optional)* Attach a Render Persistent Disk mounted at `/var/data` and set `LSTM_LAB_DB_PATH=/var/data/lstm_lab.db` to persist SQLite progress across redeploys.

## Running Locally

### 1. Start the FastAPI Backend (Port 8000)

```bash
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Start the Frontend (Port 5173)

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies `/api/*` directly to the FastAPI backend.

## Verification Commands

- Frontend math & BPTT finite-difference tests: `cd frontend && npm test`
- Frontend TypeScript & production bundle: `cd frontend && npm run build`
- Backend unit, PyTorch training & sandbox tests: `cd backend && python3 -m unittest tests/test_backend.py -v`
