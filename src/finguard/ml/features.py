"""Deterministic feature engineering shared between training and real-time inference."""

import numpy as np
import pandas as pd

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

RISKY_CATEGORIES = {"electronics", "digital_goods", "crypto_exchange", "luxury_retail"}

FEATURE_COLUMNS = [
    "amount",
    "amount_log",
    "country_mismatch",
    "velocity_1h",
    "velocity_24h",
    "velocity_ratio",
    "account_age_days",
    "is_new_account",
    "is_card_present",
    "hour_of_day",
    "is_night",
    "distance_from_home_km",
    "is_risky_category",
    *[f"cat_{c}" for c in MERCHANT_CATEGORIES],
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transform raw transaction records into model-ready numeric features."""
    out = pd.DataFrame(index=df.index)
    out["amount"] = df["amount"].astype(float)
    out["amount_log"] = np.log1p(out["amount"])
    out["country_mismatch"] = df["country_mismatch"].astype(int)
    out["velocity_1h"] = df["velocity_1h"].astype(int)
    out["velocity_24h"] = df["velocity_24h"].astype(int)
    out["velocity_ratio"] = out["velocity_1h"] / np.maximum(out["velocity_24h"], 1)
    out["account_age_days"] = df["account_age_days"].astype(int)
    out["is_new_account"] = (out["account_age_days"] < 30).astype(int)
    out["is_card_present"] = df["is_card_present"].astype(int)
    out["hour_of_day"] = df["hour_of_day"].astype(int)
    out["is_night"] = out["hour_of_day"].isin([0, 1, 2, 3, 4, 5]).astype(int)
    out["distance_from_home_km"] = df["distance_from_home_km"].astype(float)
    out["is_risky_category"] = df["merchant_category"].isin(RISKY_CATEGORIES).astype(int)

    for cat in MERCHANT_CATEGORIES:
        out[f"cat_{cat}"] = (df["merchant_category"] == cat).astype(int)

    return out[FEATURE_COLUMNS]
