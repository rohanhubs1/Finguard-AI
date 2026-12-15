"""Generate realistic synthetic FinTech transactions, banking policies, golden eval set, and QLoRA training data."""

import json
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"

MERCHANT_CATEGORIES = [
    "grocery",
    "electronics",
    "travel",
    "restaurants",
    "digital_goods",
    "luxury_retail",
    "utilities",
    "crypto_exchange",
]

POLICIES = [
    {
        "policy_id": "POL-REG-E-01",
        "title": "Unauthorized Card-Not-Present Electronic Transaction (Reg E)",
        "category": "unauthorized_fraud",
        "content": (
            "Under Regulation E and zero-liability card network rules, if a cardholder reports an unauthorized "
            "card-not-present transaction within 60 days of the statement date and the fraud risk score exceeds 0.65 "
            "with country mismatch or velocity anomaly, issue provisional credit or auto-refund and immediately block "
            "and reissue the compromised card."
        ),
        "recommended_action": "auto_refund_and_block_card",
    },
    {
        "policy_id": "POL-REG-E-02",
        "title": "Card-Present Chip/PIN Transaction Dispute",
        "category": "card_present",
        "content": (
            "When a disputed transaction was executed in-person with EMV chip or PIN verification (is_card_present=1) "
            "and distance_from_home_km is under 25 km with low fraud probability, the claim requires physical "
            "compromise verification or merchant representment before refunding. Escalate to fraud analyst if amount > $500."
        ),
        "recommended_action": "escalate_to_fraud_analyst",
    },
    {
        "policy_id": "POL-CB-104",
        "title": "Merchant Non-Delivery of Physical Goods (Chargeback Code 13.1)",
        "category": "merchant_dispute",
        "content": (
            "If the cardholder authorized the purchase but never received the physical merchandise past the expected "
            "delivery date, and fraud risk is low, initiate merchant representment (Chargeback 13.1) requesting proof "
            "of delivery or tracking confirmation within 15 business days."
        ),
        "recommended_action": "request_merchant_representment",
    },
    {
        "policy_id": "POL-CB-133",
        "title": "Defective or Not-As-Described Merchandise (Chargeback Code 13.3)",
        "category": "merchant_dispute",
        "content": (
            "For goods or services received damaged, defective, or materially different from the merchant description, "
            "the cardholder must first attempt merchant return. If the merchant refuses, initiate representment with "
            "supporting photos and order receipt."
        ),
        "recommended_action": "request_merchant_representment",
    },
    {
        "policy_id": "POL-SUB-201",
        "title": "Recurring Subscription Billing After Cancellation",
        "category": "subscription",
        "content": (
            "When a customer is billed for a recurring subscription after providing cancellation confirmation, and "
            "account age is established with low fraud risk, initiate merchant representment under Cancelled Recurring "
            "Transaction rules."
        ),
        "recommended_action": "request_merchant_representment",
    },
    {
        "policy_id": "POL-FRD-301",
        "title": "Account Takeover & High-Velocity Burst Fraud",
        "category": "account_takeover",
        "content": (
            "Multiple rapid transactions within 1 hour (velocity_1h >= 4) combined with foreign country mismatch or "
            "unusual late-night hours indicate automated card testing or account takeover. Immediately block the card, "
            "freeze active sessions, and auto-refund confirmed unauthorized charges."
        ),
        "recommended_action": "auto_refund_and_block_card",
    },
    {
        "policy_id": "POL-FRD-305",
        "title": "Friendly Fraud / First-Party Misuse Detection",
        "category": "friendly_fraud",
        "content": (
            "If the transaction originated from the cardholder's home IP/location (country_mismatch=0, distance < 10 km), "
            "matches historical merchant category spending, and has very low fraud probability (< 0.20) on digital goods "
            "with prior usage logs, deny the unauthorized claim with device/delivery evidence."
        ),
        "recommended_action": "deny_dispute_with_evidence",
    },
    {
        "policy_id": "POL-CRY-401",
        "title": "Cryptocurrency & Instant Wire Transfer Irrevocability",
        "category": "high_risk_asset",
        "content": (
            "Authorized peer-to-peer transfers or cryptocurrency exchange purchases where the user bypassed 2FA "
            "warnings are generally irrevocable. However, if account takeover indicators (new device, country mismatch, "
            "high velocity) are present, escalate immediately to a senior fraud analyst for compliance review."
        ),
        "recommended_action": "escalate_to_fraud_analyst",
    },
    {
        "policy_id": "POL-HVAL-501",
        "title": "High-Value Transaction Dual-Control Escalation",
        "category": "escalation",
        "content": (
            "Any single disputed transaction exceeding $2,500 or involving luxury retail/travel with ambiguous risk "
            "signals (medium risk tier 0.35-0.65) must be escalated to a human fraud analyst for manual KYC and "
            "merchant verification before funds are released."
        ),
        "recommended_action": "escalate_to_fraud_analyst",
    },
    {
        "policy_id": "POL-DUP-601",
        "title": "Duplicate Processing & Double-Charge Settlement Error",
        "category": "billing_error",
        "content": (
            "If two identical authorization/settlement amounts appear for the same merchant within minutes and the "
            "customer confirms only one purchase was intended, initiate merchant representment for duplicate processing "
            "without blocking the customer's card."
        ),
        "recommended_action": "request_merchant_representment",
    },
    {
        "policy_id": "POL-NEW-701",
        "title": "New Account Early-Life Fraud Screening",
        "category": "new_account",
        "content": (
            "Accounts younger than 30 days exhibiting high-amount electronics or digital_goods purchases with "
            "country mismatch carry elevated synthetic identity risk. Escalate to fraud analyst to verify identity "
            "documents prior to issuing provisional credit."
        ),
        "recommended_action": "escalate_to_fraud_analyst",
    },
    {
        "policy_id": "POL-ATM-801",
        "title": "POS / ATM Skimming & Cloned Card Compromise",
        "category": "skimming",
        "content": (
            "When a cardholder reports transactions occurring hundreds of kilometers away while possessing the physical "
            "card (distance_from_home_km > 200, country_mismatch=1), treat as magnetic stripe skimming or BIN attack: "
            "auto-refund and permanently block the card."
        ),
        "recommended_action": "auto_refund_and_block_card",
    },
]


def generate_transactions(n_rows: int = 12000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_time = datetime(2026, 1, 1, 0, 0, 0)
    timestamps = [start_time + timedelta(minutes=int(i * 15 + rng.integers(0, 10))) for i in range(n_rows)]

    merchant_category = rng.choice(
        MERCHANT_CATEGORIES,
        size=n_rows,
        p=[0.22, 0.16, 0.12, 0.20, 0.12, 0.06, 0.08, 0.04],
    )
    account_age_days = rng.integers(1, 1800, size=n_rows)
    is_card_present = rng.choice([0, 1], size=n_rows, p=[0.62, 0.38])
    hour_of_day = rng.integers(0, 24, size=n_rows)
    country_mismatch = rng.choice([0, 1], size=n_rows, p=[0.91, 0.09])

    velocity_1h = rng.poisson(lam=1.1, size=n_rows) + (country_mismatch * rng.integers(0, 3, size=n_rows))
    velocity_24h = velocity_1h + rng.poisson(lam=2.0, size=n_rows)

    base_amount = rng.lognormal(mean=4.1, sigma=0.95, size=n_rows)
    cat_mult = np.where(np.isin(merchant_category, ["luxury_retail", "travel", "crypto_exchange"]), 2.2, 1.0)
    amount = np.round(np.clip(base_amount * cat_mult, 2.5, 9500.0), 2)

    distance_from_home_km = np.round(
        np.where(
            country_mismatch == 1,
            rng.uniform(350.0, 6000.0, size=n_rows),
            rng.exponential(scale=12.0, size=n_rows),
        ),
        2,
    )

    # True latent log-odds for fraud (~3.8% positive rate)
    logits = (
        -5.2
        + 1.9 * country_mismatch
        + 0.45 * np.maximum(velocity_1h - 2, 0)
        + 0.00055 * amount
        + 0.9 * (1 - is_card_present)
        + 0.8 * (account_age_days < 30).astype(float)
        + 0.7 * np.isin(merchant_category, ["electronics", "digital_goods", "crypto_exchange"]).astype(float)
        + 0.6 * np.isin(hour_of_day, [0, 1, 2, 3, 4]).astype(float)
        + 0.0003 * distance_from_home_km
        + rng.normal(0, 0.45, size=n_rows)
    )
    probs = 1.0 / (1.0 + np.exp(-logits))
    is_fraud = (rng.uniform(0, 1, size=n_rows) < probs).astype(int)

    df = pd.DataFrame(
        {
            "transaction_id": [f"TXN-{100000 + i}" for i in range(n_rows)],
            "timestamp": [t.isoformat() for t in timestamps],
            "amount": amount,
            "merchant_category": merchant_category,
            "country_mismatch": country_mismatch,
            "velocity_1h": velocity_1h,
            "velocity_24h": velocity_24h,
            "account_age_days": account_age_days,
            "is_card_present": is_card_present,
            "hour_of_day": hour_of_day,
            "distance_from_home_km": distance_from_home_km,
            "is_fraud": is_fraud,
        }
    )
    return df


def generate_golden_eval() -> list[dict]:
    """Generate 60 diverse golden evaluation cases covering all policy & risk scenarios."""
    templates = [
        {
            "dispute_text": "I never authorized this $1,650 electronics order from another country. My card 4111-2222-3333-4444 is still with me.",
            "expected_policy_ids": ["POL-REG-E-01", "POL-ATM-801"],
            "expected_action": "auto_refund_and_block_card",
            "tx": {"amount": 1650.0, "merchant_category": "electronics", "country_mismatch": 1, "velocity_1h": 5, "velocity_24h": 7, "account_age_days": 420, "is_card_present": 0, "hour_of_day": 2, "distance_from_home_km": 2400.0},
        },
        {
            "dispute_text": "Rapid burst of 6 unauthorized digital goods charges happened at 3 AM from overseas.",
            "expected_policy_ids": ["POL-FRD-301", "POL-REG-E-01"],
            "expected_action": "auto_refund_and_block_card",
            "tx": {"amount": 480.0, "merchant_category": "digital_goods", "country_mismatch": 1, "velocity_1h": 6, "velocity_24h": 8, "account_age_days": 300, "is_card_present": 0, "hour_of_day": 3, "distance_from_home_km": 3100.0},
        },
        {
            "dispute_text": "I ordered a laptop online 3 weeks ago and the merchant never shipped or delivered the package.",
            "expected_policy_ids": ["POL-CB-104"],
            "expected_action": "request_merchant_representment",
            "tx": {"amount": 890.0, "merchant_category": "electronics", "country_mismatch": 0, "velocity_1h": 1, "velocity_24h": 1, "account_age_days": 650, "is_card_present": 0, "hour_of_day": 15, "distance_from_home_km": 4.2},
        },
        {
            "dispute_text": "I cancelled my streaming subscription last month and have the email confirmation, yet they billed me again.",
            "expected_policy_ids": ["POL-SUB-201"],
            "expected_action": "request_merchant_representment",
            "tx": {"amount": 29.99, "merchant_category": "digital_goods", "country_mismatch": 0, "velocity_1h": 1, "velocity_24h": 2, "account_age_days": 800, "is_card_present": 0, "hour_of_day": 11, "distance_from_home_km": 1.5},
        },
        {
            "dispute_text": "The restaurant charged my card twice for the exact same dinner bill within two minutes.",
            "expected_policy_ids": ["POL-DUP-601"],
            "expected_action": "request_merchant_representment",
            "tx": {"amount": 84.50, "merchant_category": "restaurants", "country_mismatch": 0, "velocity_1h": 2, "velocity_24h": 2, "account_age_days": 510, "is_card_present": 1, "hour_of_day": 20, "distance_from_home_km": 6.0},
        },
        {
            "dispute_text": "The item arrived broken and completely different from what was advertised, and the seller refuses a return.",
            "expected_policy_ids": ["POL-CB-133"],
            "expected_action": "request_merchant_representment",
            "tx": {"amount": 215.0, "merchant_category": "luxury_retail", "country_mismatch": 0, "velocity_1h": 1, "velocity_24h": 1, "account_age_days": 900, "is_card_present": 0, "hour_of_day": 14, "distance_from_home_km": 3.0},
        },
        {
            "dispute_text": "Someone used my card at a local store 5 km from my house with chip and PIN for $620.",
            "expected_policy_ids": ["POL-REG-E-02"],
            "expected_action": "escalate_to_fraud_analyst",
            "tx": {"amount": 620.0, "merchant_category": "electronics", "country_mismatch": 0, "velocity_1h": 1, "velocity_24h": 2, "account_age_days": 400, "is_card_present": 1, "hour_of_day": 16, "distance_from_home_km": 5.0},
        },
        {
            "dispute_text": "A $3,800 luxury retail charge appeared on my statement; I am unsure if my family member used it.",
            "expected_policy_ids": ["POL-HVAL-501"],
            "expected_action": "escalate_to_fraud_analyst",
            "tx": {"amount": 3800.0, "merchant_category": "luxury_retail", "country_mismatch": 0, "velocity_1h": 2, "velocity_24h": 3, "account_age_days": 200, "is_card_present": 0, "hour_of_day": 18, "distance_from_home_km": 12.0},
        },
        {
            "dispute_text": "I sent funds to a crypto exchange and want to reverse the wire transfer because the price dropped.",
            "expected_policy_ids": ["POL-CRY-401"],
            "expected_action": "escalate_to_fraud_analyst",
            "tx": {"amount": 1500.0, "merchant_category": "crypto_exchange", "country_mismatch": 0, "velocity_1h": 1, "velocity_24h": 1, "account_age_days": 150, "is_card_present": 0, "hour_of_day": 13, "distance_from_home_km": 2.0},
        },
        {
            "dispute_text": "My 10-day-old account shows a $1,200 electronics purchase from abroad that I want investigated.",
            "expected_policy_ids": ["POL-NEW-701", "POL-REG-E-01"],
            "expected_action": "escalate_to_fraud_analyst",
            "tx": {"amount": 1200.0, "merchant_category": "electronics", "country_mismatch": 1, "velocity_1h": 2, "velocity_24h": 2, "account_age_days": 10, "is_card_present": 0, "hour_of_day": 12, "distance_from_home_km": 1800.0},
        },
    ]

    cases = []
    for idx in range(60):
        base = templates[idx % len(templates)]
        tx = dict(base["tx"])
        tx["transaction_id"] = f"EVAL-{idx + 1:03d}"
        # Slight deterministic jitter on amount for variety
        tx["amount"] = round(tx["amount"] * (0.95 + 0.02 * (idx % 6)), 2)
        cases.append(
            {
                "case_id": f"CASE-{idx + 1:03d}",
                "dispute_text": base["dispute_text"],
                "transaction": tx,
                "expected_policy_ids": base["expected_policy_ids"],
                "expected_action": base["expected_action"],
            }
        )
    return cases


def export_qlora_dataset(golden_cases: list[dict], policies: list[dict], out_path: Path) -> None:
    policy_map = {p["policy_id"]: p for p in policies}
    with out_path.open("w", encoding="utf-8") as f:
        for case in golden_cases:
            pol_id = case["expected_policy_ids"][0]
            pol = policy_map[pol_id]
            instruction = (
                "You are FinGuard AI, a financial dispute triage assistant. "
                "Given the transaction metadata, customer dispute, and retrieved policy, "
                "output a valid JSON object with keys: recommended_action, policy_id, resolution_summary."
            )
            user_input = json.dumps(
                {
                    "transaction": case["transaction"],
                    "dispute_text": case["dispute_text"],
                    "retrieved_policy": {"policy_id": pol_id, "title": pol["title"], "content": pol["content"]},
                }
            )
            target = json.dumps(
                {
                    "recommended_action": case["expected_action"],
                    "policy_id": pol_id,
                    "resolution_summary": f"Applied {pol['title']} ({pol_id}) -> {case['expected_action']}.",
                }
            )
            f.write(json.dumps({"instruction": instruction, "input": user_input, "output": target}) + "\n")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_transactions()
    df.to_csv(DATA_DIR / "transactions.csv", index=False)

    with (DATA_DIR / "policies.json").open("w", encoding="utf-8") as f:
        json.dump(POLICIES, f, indent=2)

    golden_cases = generate_golden_eval()
    with (DATA_DIR / "golden_eval.json").open("w", encoding="utf-8") as f:
        json.dump(golden_cases, f, indent=2)

    export_qlora_dataset(golden_cases, POLICIES, DATA_DIR / "qlora_train.jsonl")

    fraud_rate = df["is_fraud"].mean() * 100
    print(f"Generated {len(df)} transactions (fraud rate: {fraud_rate:.2f}%) -> {DATA_DIR / 'transactions.csv'}")
    print(f"Generated {len(POLICIES)} policies -> {DATA_DIR / 'policies.json'}")
    print(f"Generated {len(golden_cases)} golden eval cases -> {DATA_DIR / 'golden_eval.json'}")
    print(f"Generated QLoRA instruction dataset -> {DATA_DIR / 'qlora_train.jsonl'}")


if __name__ == "__main__":
    main()
