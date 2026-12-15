"""Central configuration for FinGuard AI."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    data_dir: Path = ROOT_DIR / "data"
    artifacts_dir: Path = ROOT_DIR / "artifacts"
    policies_path: Path = ROOT_DIR / "data" / "policies.json"
    transactions_path: Path = ROOT_DIR / "data" / "transactions.csv"
    golden_eval_path: Path = ROOT_DIR / "data" / "golden_eval.json"

    # ML & Decision Thresholds
    risk_escalation_threshold: float = 0.65
    confidence_escalation_threshold: float = 0.55

    # Retrieval
    embedding_backend: str = "tfidf"  # 'tfidf' or 'sentence_transformers'
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    rrf_k: int = 60

    # Optional external LLM / HF
    openai_api_key: str = ""
    hf_token: str = ""
    mlflow_tracking_uri: str = f"file:{ROOT_DIR / 'mlruns'}"


settings = Settings()
