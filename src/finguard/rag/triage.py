"""Dispute triage engine combining ML risk score, Hybrid RAG policies, and confidence routing."""

from src.finguard.config import settings
from src.finguard.ml.predictor import FraudPredictor
from src.finguard.rag.guardrails import redact_pii
from src.finguard.rag.retriever import HybridPolicyRetriever
from src.finguard.schemas import (
    DisputeTriageRequest,
    DisputeTriageResponse,
    RetrievedPolicy,
)


class DisputeTriageEngine:
    """Orchestrates PII redaction, LightGBM+SHAP scoring, Hybrid RAG, and escalation routing."""

    def __init__(self) -> None:
        self.predictor = FraudPredictor()
        self.retriever = HybridPolicyRetriever()

    def triage(self, request: DisputeTriageRequest) -> DisputeTriageResponse:
        redacted_text = redact_pii(request.dispute_text)
        fraud_score = self.predictor.predict(request.transaction)

        # Enrich retrieval query only with risk-relevant signals to avoid drowning out dispute text
        tx = request.transaction
        semantic_hints = []
        if fraud_score.risk_tier != "low":
            semantic_hints.append(tx.merchant_category.replace("_", " "))
            if tx.is_card_present == 0:
                semantic_hints.append("card-not-present unauthorized")
        if tx.country_mismatch == 1:
            semantic_hints.append("cross-border country mismatch overseas")
        if tx.velocity_1h >= 4:
            semantic_hints.append("high velocity burst rapid transactions")
        if tx.account_age_days < 30:
            semantic_hints.append("new account early life")
        if tx.amount > 2500:
            semantic_hints.append("high value transaction")
        if tx.distance_from_home_km > 200:
            semantic_hints.append("far from home skimming")

        enriched_query = f"{redacted_text} {' '.join(semantic_hints)}".strip()
        retrieved = self.retriever.retrieve(enriched_query, top_k=3)
        top_policy = retrieved[0]

        # Decision & confidence synthesis
        action = top_policy["recommended_action"]
        escalate = False
        escalation_reason = None

        # High-value or ambiguous risk guardrails override auto-decisions
        if tx.amount > 2500 and fraud_score.risk_tier == "medium":
            action = "escalate_to_fraud_analyst"
            escalate = True
            escalation_reason = "High-value transaction (>$2,500) with medium risk tier requires dual control."
        elif tx.account_age_days < 30 and tx.country_mismatch == 1:
            action = "escalate_to_fraud_analyst"
            escalate = True
            escalation_reason = "New account (<30 days) with cross-border mismatch requires KYC review."
        elif action == "escalate_to_fraud_analyst":
            escalate = True
            escalation_reason = f"Policy {top_policy['policy_id']} mandates analyst review."

        # Confidence combines retrieval margin and risk clarity
        rrf_margin = retrieved[0]["rrf_score"] - (retrieved[1]["rrf_score"] if len(retrieved) > 1 else 0.0)
        risk_clarity = abs(fraud_score.fraud_probability - 0.5) * 2.0
        confidence = round(min(0.98, max(0.45, 0.62 + 0.25 * risk_clarity + min(rrf_margin * 15, 0.12))), 4)

        if confidence < settings.confidence_escalation_threshold and not escalate:
            escalate = True
            action = "escalate_to_fraud_analyst"
            escalation_reason = f"Confidence ({confidence:.2f}) below escalation threshold."

        drivers_str = ", ".join(
            f"{d.feature}={d.value} ({d.shap_impact:+.3f})" for d in fraud_score.top_drivers
        )
        summary = (
            f"Scored {tx.transaction_id} at {fraud_score.fraud_probability:.1%} fraud probability "
            f"({fraud_score.risk_tier} risk; top SHAP drivers: {drivers_str}). "
            f"Matched policy {top_policy['policy_id']} ({top_policy['title']}) -> {action}."
        )

        return DisputeTriageResponse(
            transaction_id=tx.transaction_id,
            redacted_dispute_text=redacted_text,
            fraud_score=fraud_score,
            recommended_action=action,
            confidence=confidence,
            escalate_to_human=escalate,
            escalation_reason=escalation_reason,
            retrieved_policies=[
                RetrievedPolicy(
                    policy_id=p["policy_id"],
                    title=p["title"],
                    rrf_score=p["rrf_score"],
                    snippet=p["content"][:180] + ("..." if len(p["content"]) > 180 else ""),
                )
                for p in retrieved
            ],
            resolution_summary=summary,
        )
