"""Async FastAPI serving layer for FinGuard AI."""

from contextlib import asynccontextmanager
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from src.finguard.api.ui import DASHBOARD_HTML
from src.finguard.config import settings
from src.finguard.rag.triage import DisputeTriageEngine
from src.finguard.schemas import (
    DisputeTriageRequest,
    DisputeTriageResponse,
    FraudScoreResponse,
    TransactionInput,
)

_engine: DisputeTriageEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _engine
    if (settings.artifacts_dir / "fraud_model.joblib").exists():
        _engine = DisputeTriageEngine()
    yield
    _engine = None


app = FastAPI(
    title="FinGuard AI",
    description="Hybrid Fraud Risk Scoring & Dispute Resolution Engine",
    version="0.1.0",
    lifespan=lifespan,
)


def _get_engine() -> DisputeTriageEngine:
    global _engine
    if _engine is None:
        _engine = DisputeTriageEngine()
    return _engine


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    return DASHBOARD_HTML


@app.get("/health")
async def health() -> dict:
    model_ready = (settings.artifacts_dir / "fraud_model.joblib").exists()
    return {"status": "ok", "model_ready": model_ready}


@app.post("/v1/score", response_model=FraudScoreResponse)
async def score_transaction(tx: TransactionInput) -> FraudScoreResponse:
    try:
        return _get_engine().predictor.predict(tx)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/v1/triage", response_model=DisputeTriageResponse)
async def triage_dispute(req: DisputeTriageRequest) -> DisputeTriageResponse:
    try:
        return _get_engine().triage(req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/v1/metrics")
async def get_metrics() -> dict:
    eval_path = settings.artifacts_dir / "eval_report.json"
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation report not found. Run eval/eval.py.")
    return json.loads(eval_path.read_text(encoding="utf-8"))
