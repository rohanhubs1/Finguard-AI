"""Pydantic schemas for API requests, responses, and structured triage outputs."""

from typing import Literal
from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    transaction_id: str = Field(..., examples=["TXN-90421"])
    amount: float = Field(..., gt=0, examples=[1450.00])
    merchant_category: str = Field(..., examples=["electronics"])
    country_mismatch: int = Field(0, ge=0, le=1)
    velocity_1h: int = Field(1, ge=0, description="Transactions by account in past 1h")
    velocity_24h: int = Field(2, ge=0, description="Transactions by account in past 24h")
    account_age_days: int = Field(120, ge=0)
    is_card_present: int = Field(0, ge=0, le=1)
    hour_of_day: int = Field(14, ge=0, le=23)
    distance_from_home_km: float = Field(5.0, ge=0)


class ShapDriver(BaseModel):
    feature: str
    value: float
    shap_impact: float


class FraudScoreResponse(BaseModel):
    transaction_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    risk_tier: Literal["low", "medium", "high"]
    top_drivers: list[ShapDriver]


class DisputeTriageRequest(BaseModel):
    transaction: TransactionInput
    dispute_text: str = Field(
        ...,
        min_length=10,
        examples=[
            "I did not authorize this $1,450 electronics purchase from overseas. My card 4111-xxxx-xxxx-1234 is still in my wallet."
        ],
    )


class RetrievedPolicy(BaseModel):
    policy_id: str
    title: str
    rrf_score: float
    snippet: str


class DisputeTriageResponse(BaseModel):
    transaction_id: str
    redacted_dispute_text: str
    fraud_score: FraudScoreResponse
    recommended_action: Literal[
        "auto_refund_and_block_card",
        "request_merchant_representment",
        "escalate_to_fraud_analyst",
        "deny_dispute_with_evidence",
    ]
    confidence: float = Field(..., ge=0.0, le=1.0)
    escalate_to_human: bool
    escalation_reason: str | None = None
    retrieved_policies: list[RetrievedPolicy]
    resolution_summary: str
