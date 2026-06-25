"""
config.py
---------
Central configuration and environment variable management.

Design decisions:
- load_dotenv() is called at import time so any module that imports
  from config has guaranteed access to env vars regardless of whether
  the caller remembered to call load_dotenv() themselves.
- All configuration is exposed as typed module-level constants so
  IDEs provide autocomplete and type checkers catch typos at dev time
  rather than at runtime.
- Config values are validated at startup via _validate_config() so
  the application fails loudly on first import if the environment is
  misconfigured, rather than failing silently mid-run on the first
  API call or file operation.

C# equivalent: IOptions<T> pattern with IConfiguration in .NET Core,
loaded from appsettings.json + environment variable overrides.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file before reading any os.environ values.
# Searches for .env starting from the current working directory upward.
load_dotenv()


# ── Paths ─────────────────────────────────────────────────────────────────────

# Project root = two levels above this file (src/infrastructure/config.py)
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent

DATA_PATH: str = str(PROJECT_ROOT / "data" / "transactions_mock.csv")
MODEL_PATH: str = str(PROJECT_ROOT / "models" / "finance_model.joblib")
LOG_PATH: str = str(PROJECT_ROOT / "logs" / "app.log")


# ── API Keys ──────────────────────────────────────────────────────────────────

ANTHROPIC_API_KEY: str | None = os.environ.get("ANTHROPIC_API_KEY")


# ── Model Hyperparameters ────────────────────────────────────────────────────
# Centralised here so changing a hyperparameter requires editing one
# file, not hunting through model training code.

RF_N_ESTIMATORS: int = 100
RF_RANDOM_STATE: int = 42

# Feature columns used for training and prediction.
# Must be kept in sync with the feature engineering pipeline.
# Changing this list requires a model retrain.
FEATURE_COLS: list[str] = [
    "month",
    "avg_transaction",
    "num_transactions",
    "avoidable_spend",
    "necessary_spend",
    "weekend_spend",
    "lag_avg_transaction",
    "lag_num_transactions",
    "rolling_3m_spend",
]


# ── Anomaly Detection ─────────────────────────────────────────────────────────

DEFAULT_Z_THRESHOLD: float = 2.0


# ── Validation ───────────────────────────────────────────────────────────────

def _validate_config() -> None:
    """
    Validates critical configuration at import time.

    Raises:
        FileNotFoundError: If the data directory does not exist.
        Warning: Printed (not raised) if the API key is missing,
                 since the app can run in offline mode without it.
    """
    data_dir = PROJECT_ROOT / "data"
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}. "
            "Run: mkdir -p data && cp your_transactions.csv data/transactions_mock.csv"
        )

    if ANTHROPIC_API_KEY is None:
        # Non-fatal: the app degrades gracefully without the API key.
        # The insights module will catch the missing key at call time.
        print(
            "[CONFIG WARNING] ANTHROPIC_API_KEY not set. "
            "AI insights will be unavailable. "
            "Add it to your .env file: ANTHROPIC_API_KEY=sk-ant-..."
        )


_validate_config()
