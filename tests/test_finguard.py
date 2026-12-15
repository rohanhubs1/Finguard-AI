"""Unit and API integration tests for FinGuard AI."""

from fastapi.testclient import TestClient
from src.finguard.api.app import app
from src.finguard.rag.guardrails import redact_pii
from src.finguard.rag.retriever import HybridPolicyRetriever


def test_pii_redaction():
    raw = "My card 4111-2222-3333-4444 and email user@example.com or phone 555-123-4567."
    cleaned = redact_pii(raw)
    assert "4111-2222-3333-4444" not in cleaned
    assert "user@example.com" not in cleaned
    assert "555-123-4567" not in cleaned
    assert "[REDACTED_CARD]" in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert "[REDACTED_PHONE]" in cleaned


def test_hybrid_retriever_returns_relevant_policy():
    retriever = HybridPolicyRetriever()
    results = retriever.retrieve("unauthorized overseas electronics purchase velocity", top_k=3)
    assert len(results) == 3
    ids = [r["policy_id"] for r in results]
    assert "POL-REG-E-01" in ids or "POL-FRD-301" in ids


def test_api_health_and_triage():
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "FinGuard AI" in home.text

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_ready"] is True

        tx_payload = {
            "transaction_id": "TXN-TEST-01",
            "amount": 1650.0,
            "merchant_category": "electronics",
            "country_mismatch": 1,
            "velocity_1h": 5,
            "velocity_24h": 7,
            "account_age_days": 400,
            "is_card_present": 0,
            "hour_of_day": 2,
            "distance_from_home_km": 2200.0,
        }
        score_resp = client.post("/v1/score", json=tx_payload)
        assert score_resp.status_code == 200
        assert 0.0 <= score_resp.json()["fraud_probability"] <= 1.0

        payload = {
            "transaction": tx_payload,
            "dispute_text": "Unauthorized purchase on my card 4111-2222-3333-4444 from another country.",
        }
        resp = client.post("/v1/triage", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["transaction_id"] == "TXN-TEST-01"
        assert "4111-2222-3333-4444" not in data["redacted_dispute_text"]
        assert len(data["fraud_score"]["top_drivers"]) == 3
        assert len(data["retrieved_policies"]) == 3
