# FinGuard AI — Hybrid Fraud Risk & Dispute Resolution Engine

An end-to-end FinTech AI decision platform that combines **tabular ML fraud scoring**, **Hybrid RAG policy retrieval**, **QLoRA fine-tuned dispute resolution**, **automated evaluation**, and **FastAPI + Docker** deployment.

## Architecture

```mermaid
flowchart LR
    A[Transaction + Dispute Ticket] --> B[PII Redaction & Guardrails]
    B --> C[LightGBM Fraud Scorer + SHAP]
    B --> D[Hybrid RAG: BM25 + Dense Vectors + RRF]
    D --> E[Cross-Encoder Reranker]
    C --> F[Decision & Confidence Router]
    E --> F
    F -->|High Confidence| G[Structured Resolution Generator / QLoRA LLM]
    F -->|Low Confidence / High Risk| H[Human-in-the-Loop Escalation]
    G --> I[Pydantic Schema Validation]
```

## Core Capabilities

1. **Tabular ML & Explainability (`src/finguard/ml/`):**
   - Time-aware train/test splitting to prevent temporal data leakage.
   - Imbalanced fraud classification with **LightGBM**, probability calibration, and **SHAP** top-driver explanations.
   - Experiment & metric tracking via **MLflow** (with local JSON fallback).
2. **Hybrid RAG & Guardrails (`src/finguard/rag/`):**
   - Dual-index retrieval combining **BM25** lexical search and **dense vector** similarity fused via **Reciprocal Rank Fusion (RRF)** and optional cross-encoder reranking.
   - Regex-based **PII redaction** (card numbers, SSNs, emails, phone numbers) before retrieval/generation.
   - Strict **Pydantic** structured output validation and confidence-based human-in-the-loop escalation.
3. **LLM Fine-Tuning (`src/finguard/finetune/`):**
   - Ready-to-run **QLoRA (`peft` + `trl`)** fine-tuning script for open-weight models (e.g., `Qwen/Qwen2.5-3B-Instruct` or `meta-llama/Llama-3.2-3B-Instruct`) on dispute triage JSON generation.
4. **Automated Evaluation (`eval/eval.py`):**
   - Benchmarks PR-AUC, ROC-AUC, Brier Score, Retrieval Recall@K, MRR, JSON schema validity, and p95 latency on a golden evaluation dataset.
5. **Production Serving (`src/finguard/api/`):**
   - Async **FastAPI** service with `/health`, `/v1/score`, `/v1/triage`, and `/v1/metrics` endpoints, containerized with **Docker** and tested via **GitHub Actions**.

## Quickstart

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
.venv\Scripts\activate  # Windows (or source .venv/bin/activate on Linux/Mac)
pip install -r requirements.txt

# 2. Generate synthetic FinTech transactions, policies, and golden eval set
python scripts/generate_data.py

# 3. Train & calibrate the LightGBM fraud scorer + SHAP artifacts
python -m src.finguard.ml.train

# 4. Run the automated evaluation suite
python eval/eval.py

# 5. Start the FastAPI server + Interactive Web Dashboard
uvicorn src.finguard.api.app:app --reload
# Open http://127.0.0.1:8000 for the live UI, or http://127.0.0.1:8000/docs for Swagger
```

## Observed Benchmark Results

Evaluated on `1,800` time-ordered held-out transactions (`3.78%` fraud rate) and `60` golden dispute triage cases:

| Component | Metric | Result |
| :--- | :--- | :--- |
| **Tabular ML (LightGBM + Platt)** | ROC-AUC | `0.7715` |
| **Tabular ML (LightGBM + Platt)** | PR-AUC | `0.2404` |
| **Tabular ML (LightGBM + Platt)** | Brier Score | `0.0325` |
| **Hybrid RAG (BM25 + Vector RRF)** | Recall@3 | `1.00` |
| **Hybrid RAG (BM25 + Vector RRF)** | MRR@3 | `0.90` |
| **Dispute Triage Engine** | Action Accuracy | `1.00` |
| **Guardrails & Schema** | PII Redaction / JSON Validity | `1.00` / `1.00` |
| **End-to-End Inference** | p50 / p95 Latency | `19.2 ms` / `20.8 ms` |

## GPU Fine-Tuning (Google Colab T4)

Open [`notebooks/finguard_qlora_colab.ipynb`](notebooks/finguard_qlora_colab.ipynb) in Google Colab with a free T4 GPU to run 4-bit QLoRA fine-tuning (`peft` + `trl`) on `data/qlora_train.jsonl`.

## Project Structure

```text
├── .github/workflows/ci.yml    # Automated pytest + eval CI gate
├── data/                       # Generated transactions, policies & golden eval set
├── eval/eval.py                # End-to-end ML + RAG + Latency benchmark suite
├── scripts/generate_data.py    # Realistic FinTech data & policy corpus generator
├── src/finguard/
│   ├── api/app.py              # Async FastAPI serving layer
│   ├── finetune/train_qlora.py # QLoRA fine-tuning pipeline (GPU / Colab)
│   ├── ml/                     # LightGBM training, calibration, SHAP, inference
│   ├── rag/                    # PII guardrails, BM25+Vector RRF, triage engine
│   ├── config.py               # Central settings & paths
│   └── schemas.py              # Pydantic request/response contracts
├── tests/                      # Unit & API integration tests
├── Dockerfile
└── requirements.txt
```
