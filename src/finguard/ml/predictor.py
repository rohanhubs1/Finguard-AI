"""Real-time fraud scoring and SHAP TreeExplainer driver attribution."""

import warnings
import joblib
import numpy as np
import pandas as pd
import shap

from src.finguard.config import settings
from src.finguard.ml.features import build_features
from src.finguard.schemas import FraudScoreResponse, ShapDriver, TransactionInput


class FraudPredictor:
    """Loads calibrated LightGBM model and computes SHAP explanations."""

    def __init__(self) -> None:
        model_path = settings.artifacts_dir / "fraud_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {model_path}. Run `python -m src.finguard.ml.train` first."
            )
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.calibrator = bundle["calibrator"]
        self.feature_columns: list[str] = bundle["feature_columns"]
        self.explainer = shap.TreeExplainer(self.model)

    def predict(self, tx: TransactionInput, top_k_drivers: int = 3) -> FraudScoreResponse:
        row_df = pd.DataFrame([tx.model_dump()])
        X = build_features(row_df)

        raw_prob = self.model.predict_proba(X)[:, 1].reshape(-1, 1)
        cal_prob = float(self.calibrator.predict_proba(raw_prob)[0, 1])

        if cal_prob >= settings.risk_escalation_threshold:
            risk_tier = "high"
        elif cal_prob >= 0.35:
            risk_tier = "medium"
        else:
            risk_tier = "low"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            shap_values = self.explainer.shap_values(X)
        # TreeExplainer for binary LightGBM may return list [neg, pos] or 2D array
        if isinstance(shap_values, list):
            impacts = np.asarray(shap_values[1])[0]
        else:
            impacts = np.asarray(shap_values)[0]

        ranked_idx = np.argsort(np.abs(impacts))[::-1][:top_k_drivers]
        top_drivers = [
            ShapDriver(
                feature=self.feature_columns[i],
                value=round(float(X.iloc[0, i]), 4),
                shap_impact=round(float(impacts[i]), 4),
            )
            for i in ranked_idx
        ]

        return FraudScoreResponse(
            transaction_id=tx.transaction_id,
            fraud_probability=round(cal_prob, 4),
            risk_tier=risk_tier,
            top_drivers=top_drivers,
        )
