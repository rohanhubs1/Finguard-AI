"""Train and calibrate the LightGBM fraud classifier with time-aware splitting."""

import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_recall_curve, roc_auc_score

from src.finguard.config import settings
from src.finguard.ml.features import FEATURE_COLUMNS, build_features


def train_and_evaluate() -> dict:
    """Train LightGBM on time-ordered split, apply Platt calibration, and save artifacts."""
    df = pd.read_csv(settings.transactions_path)
    df = df.sort_values("timestamp").reset_index(drop=True)

    n = len(df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    X_train, y_train = build_features(train_df), train_df["is_fraud"].values
    X_val, y_val = build_features(val_df), val_df["is_fraud"].values
    X_test, y_test = build_features(test_df), test_df["is_fraud"].values

    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
    )

    # Platt scaling calibration on held-out validation split
    val_raw_probs = model.predict_proba(X_val)[:, 1].reshape(-1, 1)
    calibrator = LogisticRegression(random_state=42)
    calibrator.fit(val_raw_probs, y_val)
    val_cal_probs = calibrator.predict_proba(val_raw_probs)[:, 1]

    # Tune decision threshold on validation split to maximize F1 for imbalanced fraud
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_cal_probs)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(precisions[:-1] + recalls[:-1], 1e-9)
    best_threshold = float(thresholds[int(np.argmax(f1_scores))]) if len(thresholds) > 0 else 0.5

    test_raw_probs = model.predict_proba(X_test)[:, 1].reshape(-1, 1)
    test_cal_probs = calibrator.predict_proba(test_raw_probs)[:, 1]
    test_preds = (test_cal_probs >= best_threshold).astype(int)

    metrics = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "test_fraud_rate": round(float(y_test.mean()), 4),
        "pr_auc": round(float(average_precision_score(y_test, test_cal_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, test_cal_probs)), 4),
        "brier_score": round(float(brier_score_loss(y_test, test_cal_probs)), 4),
        "optimal_threshold": round(best_threshold, 4),
        "f1_at_optimal_threshold": round(float(f1_score(y_test, test_preds)), 4),
    }

    settings.artifacts_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "calibrator": calibrator,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics,
    }
    joblib.dump(bundle, settings.artifacts_dir / "fraud_model.joblib")
    with (settings.artifacts_dir / "ml_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Optional MLflow tracking if installed
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment("finguard-fraud-ml")
        with mlflow.start_run(run_name="lgbm-platt-calibrated"):
            mlflow.log_params({"n_estimators": 300, "learning_rate": 0.05, "calibration": "platt"})
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
    except ImportError:
        pass

    print("Training complete. Held-out test metrics:")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
