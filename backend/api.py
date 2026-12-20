"""
API locale : uvicorn backend.api:app --port 8000   (lancer depuis la racine du projet)
 GET  /api/pairs | /api/dashboard/{t} | /api/jobs/{id} | /api/status/{t}
 POST /api/train/{t}?fast=&force=   entraînement (challenger) en arrière-plan ; 1 seul à la fois
 POST /api/refresh                  refresh incrémental des données + indicateurs live + alertes + prédiction (+ réentraînement auto)
 POST /api/predict                  prédiction avec paramètres (bouton « Prédire »)
 GET  /api/analyst/{t}?force=&cached_only=   analyse LLM (OPENAI_API_KEY) · POST /api/analyst/chat · GET /api/report/{t}
"""

#%%
import json, threading, time, uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from . import pipeline as P, lifecycle as L

JOBS, LOCK = {}, threading.Lock()     # LOCK : un entraînement à la fois (CPU/RAM raisonnables)


def _run(job_id, ticker, fast, force):
    job = JOBS[job_id]
    with LOCK:
        job.update(status="running", started=time.time(), stage="Démarrage", progress=1)
        try:
            res = L.train(ticker, progress=lambda p, s: job.update(progress=p, stage=s), fast=fast, force=force)
            job.update(status="done", progress=100, stage="Terminé", result=res)
        except Exception as e:                          # message lisible côté UI
            job.update(status="error", error=f"{type(e).__name__}: {e}")
        job["finished"] = time.time()


def start_job(ticker, fast=False, force=False):
    for j in JOBS.values():                              # évite les doublons si déjà en file/en cours
        if j["ticker"] == ticker and j["status"] in ("queued", "running"):
            return j
    jid = uuid.uuid4().hex[:8]
    JOBS[jid] = {"id": jid, "ticker": ticker, "status": "queued", "progress": 0, "stage": "En file d'attente", "created": time.time()}
    threading.Thread(target=_run, args=(jid, ticker, fast, force), daemon=True).start()
    return JOBS[jid]


@asynccontextmanager
async def lifespan(app):
    if not P.is_trained(P.DEFAULT_PAIR):                 # 1er lancement : EUR/USD calculé automatiquement
        start_job(P.DEFAULT_PAIR)
    yield


app = FastAPI(title="FX Forecast API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _dash(t):
    f = P.current_dir(t) / "dashboard.json"
    return json.loads(f.read_text())


@app.get("/api/pairs")
def pairs():
    out = []
    for t, label in P.PAIRS.items():
        row = {"ticker": t, "label": label, "trained": P.is_trained(t)}
        if row["trained"]:
            d = _dash(t); b = d["kpi"]["best_model"]; m = d["models"][b]
            row.update(trained_at=d["trained_at"][:16], version=d["version"], best_model=b, trust=d["trust"]["score"], grade=d["trust"]["grade"],
                       balanced_accuracy=m["balanced_accuracy"], auc=m.get("auc"), sharpe=m["backtest"]["sharpe"], verdict=m["validation"]["verdict"])
        out.append(row)
    return {"pairs": out, "default": P.DEFAULT_PAIR}


@app.get("/api/dashboard/{ticker}")
def dashboard(ticker: str):
    if not P.is_trained(ticker): raise HTTPException(404, "Paire non entraînée")
    return {**_dash(ticker), "history": L.history(ticker)}


@app.post("/api/train/{ticker}")
def train(ticker: str, fast: bool = False, force: bool = False):
    if ticker not in P.PAIRS: raise HTTPException(400, f"Ticker hors liste : {list(P.PAIRS)}")
    return start_job(ticker, fast, force)


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in JOBS: raise HTTPException(404, "Job inconnu")
    j = JOBS[job_id]; return {**j, "elapsed": round((j.get("finished") or time.time()) - j.get("started", j["created"]), 1)}


class PredictReq(BaseModel):
    ticker: str = P.DEFAULT_PAIR
    model: str = "Ensemble"
    horizon: int = Field(12, ge=1, le=24)           # barres 1h (max = plus grand horizon entraîné)
    confidence: float = Field(0.9, ge=0.5, le=0.99)
    band: float = Field(P.BAND, ge=0.0, le=0.2)    # zone neutre autour du seuil
    refresh: bool = True
    auto_retrain: bool = True


def _need(t):
    if not P.is_trained(t): raise HTTPException(404, "Paire non entraînée")


@app.post("/api/predict")
def predict(r: PredictReq):
    _need(r.ticker)
    try:
        return L.live(r.ticker, r.refresh, r.model, r.horizon, r.confidence, r.band)["prediction"]
    except Exception as e:
        raise HTTPException(502, f"Prédiction impossible (Yahoo/données) : {e}")


@app.post("/api/refresh")
def refresh(r: PredictReq):
    _need(r.ticker)
    try:
        out = L.live(r.ticker, r.refresh, r.model, r.horizon, r.confidence, r.band)
    except Exception as e:
        raise HTTPException(502, f"Refresh impossible : {e}")
    out["retrain_job"] = start_job(r.ticker) if (r.refresh and r.auto_retrain and out["status"]["retrain_due"]) else None
    return out


@app.get("/api/status/{ticker}")
def status(ticker: str):
    _need(ticker); return L.live(ticker, False, log=False)["status"]


@app.get("/api/analyst/{ticker}")
def analyst(ticker: str, force: bool = False, cached_only: bool = False):
    _need(ticker)
    from llm_analyst import analyst as A
    try:
        return A.analyze(ticker, force, cached_only)
    except Exception as e:
        raise HTTPException(400, str(e))


class ChatReq(BaseModel):
    ticker: str
    question: str = Field(..., max_length=600)


@app.post("/api/analyst/chat")
def analyst_chat(r: ChatReq):
    _need(r.ticker)
    from llm_analyst import analyst as A
    try:
        return {"answer": A.chat(r.ticker, r.question)}
    except Exception as e:
        raise HTTPException(400, str(e))


@app.get("/api/report/{ticker}", response_class=PlainTextResponse)
def report(ticker: str, force: bool = False):
    _need(ticker)
    from llm_analyst import analyst as A
    try:
        return A.report_md(ticker, force)
    except Exception as e:
        raise HTTPException(400, str(e))
