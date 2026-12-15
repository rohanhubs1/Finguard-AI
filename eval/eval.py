"""Automated end-to-end evaluation suite for ML, Hybrid RAG, Guardrails, and Latency."""

import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.finguard.config import settings
from src.finguard.rag.triage import DisputeTriageEngine
from src.finguard.schemas import DisputeTriageRequest, TransactionInput


def run_eval() -> dict:
    with settings.golden_eval_path.open("r", encoding="utf-8") as f:
        cases = json.load(f)

    engine = DisputeTriageEngine()

    recall_hits = 0
    mrr_sum = 0.0
    action_hits = 0
    schema_valid = 0
    pii_clean = 0
    latencies_ms = []

    for case in cases:
        req = DisputeTriageRequest(
            transaction=TransactionInput(**case["transaction"]),
            dispute_text=case["dispute_text"],
        )
        t0 = time.perf_counter()
        resp = engine.triage(req)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        retrieved_ids = [p.policy_id for p in resp.retrieved_policies]
        expected_ids = set(case["expected_policy_ids"])

        if expected_ids.intersection(retrieved_ids):
            recall_hits += 1
        for rank, pid in enumerate(retrieved_ids, start=1):
            if pid in expected_ids:
                mrr_sum += 1.0 / rank
                break

        if resp.recommended_action == case["expected_action"]:
            action_hits += 1

        if resp.transaction_id == case["transaction"]["transaction_id"] and resp.resolution_summary:
            schema_valid += 1

        if "4111-2222-3333-4444" not in resp.redacted_dispute_text:
            pii_clean += 1

    n = len(cases)
    ml_metrics_path = settings.artifacts_dir / "ml_metrics.json"
    ml_metrics = json.loads(ml_metrics_path.read_text(encoding="utf-8")) if ml_metrics_path.exists() else {}

    report = {
        "eval_cases": n,
        "ml_metrics": ml_metrics,
        "rag_recall_at_3": round(recall_hits / n, 4),
        "rag_mrr_at_3": round(mrr_sum / n, 4),
        "triage_action_accuracy": round(action_hits / n, 4),
        "schema_validity_rate": round(schema_valid / n, 4),
        "pii_redaction_rate": round(pii_clean / n, 4),
        "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
    }

    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    with (settings.artifacts_dir / "eval_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Evaluation Report:")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_eval()
