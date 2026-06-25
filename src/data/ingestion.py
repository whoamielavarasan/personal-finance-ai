"""
ingestion.py
------------
Data ingestion and cleaning pipeline.

Responsibility: Load raw CSV transaction data and return a clean,
typed, validated DataFrame ready for feature engineering and analytics.

Single responsibility principle: this module knows nothing about ML,
analytics, or insights. It only knows how to transform raw CSV bytes
into a clean, typed DataFrame.

C# equivalent: a Repository class or an ETL service that reads from
a data source and returns strongly-typed domain objects.
"""

import pandas as pd

from src.infrastructure.logger import get_logger
from src.infrastructure.config import FEATURE_COLS

logger = get_logger(__name__)


# Columns that must be present in the CSV for the pipeline to function.
# Any CSV missing these columns will fail loudly at load time rather
# than silently producing wrong results downstream.
_REQUIRED_COLUMNS: frozenset[str] = frozenset([
    "date", "description", "amount", "category", "spend_type", "account"
])


def load_and_clean(filepath: str) -> pd.DataFrame:
    """
    Load a transactions CSV and return a clean, typed DataFrame.

    Pipeline steps (in order):
        1. Read CSV
        2. Validate required columns exist
        3. Parse date strings to datetime64
        4. Parse amount strings to float64
        5. Normalise text (strip whitespace, title-case category)
        6. Drop rows with nulls in critical columns
        7. Drop exact duplicate rows
        8. Reset index to contiguous 0-based integers
        9. Backfill spend_type for any rows missing it

    Args:
        filepath: Absolute or relative path to the transactions CSV.

    Returns:
        pd.DataFrame: Clean, typed, deduplicated transaction data.

    Raises:
        FileNotFoundError: If the CSV path does not exist.
        ValueError: If required columns are missing from the CSV.
    """
    logger.info("Loading transactions from: %s", filepath)

    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        logger.error("Transactions file not found: %s", filepath)
        raise

    logger.info("Raw rows loaded: %d", len(df))

    df = _validate_columns(df, filepath)
    df = _parse_dates(df)
    df = _parse_amounts(df)
    df = _normalise_text(df)
    df = _drop_invalid_rows(df)
    df = _drop_exact_duplicates(df)
    df = df.reset_index(drop=True)
    df = _backfill_spend_type(df)

    logger.info("Clean rows after pipeline: %d", len(df))
    return df


# ── Private pipeline steps ────────────────────────────────────────────────────


def _validate_columns(df: pd.DataFrame, filepath: str) -> pd.DataFrame:
    """Raise ValueError if any required column is absent."""
    missing = _REQUIRED_COLUMNS - set(df.columns)
    if missing:
        msg = f"Missing required columns in {filepath}: {sorted(missing)}"
        logger.error(msg)
        raise ValueError(msg)
    return df


def _parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the date column from string to datetime64.
    errors='coerce' turns unparseable dates into NaT (null datetime)
    rather than crashing. NaT rows are removed in _drop_invalid_rows().
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    nat_count = df["date"].isna().sum()
    if nat_count > 0:
        logger.warning("Coerced %d unparseable date(s) to NaT", nat_count)
    return df


def _parse_amounts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the amount column to float64.
    errors='coerce' turns non-numeric strings (e.g. 'INVALID') into NaN.
    """
    df = df.copy()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    nan_count = df["amount"].isna().sum()
    if nan_count > 0:
        logger.warning("Coerced %d non-numeric amount(s) to NaN", nan_count)
    return df


def _normalise_text(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and title-case the category column."""
    df = df.copy()
    df["description"] = df["description"].str.strip()
    df["category"] = df["category"].str.strip().str.title()
    return df


def _drop_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows where any critical column is null."""
    before = len(df)
    df = df.dropna(subset=["date", "amount", "category"])
    dropped = before - len(df)
    if dropped > 0:
        logger.warning("Dropped %d row(s) with null critical fields", dropped)
    return df


def _drop_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows where every column is identical.
    keep='first' retains the first occurrence of a duplicate group.

    Limitation: this cannot distinguish between two genuinely identical
    purchases (e.g. buying the same item twice in one Costco visit) and
    a data export duplicate. Known and accepted for this dataset size.
    """
    before = len(df)
    df = df.drop_duplicates(keep="first")
    dropped = before - len(df)
    if dropped > 0:
        logger.warning("Dropped %d exact duplicate row(s)", dropped)
    return df


# ── Spend type helpers ────────────────────────────────────────────────────────

# Fallback classification map used ONLY to fill missing spend_type values.
# The primary source of truth for spend_type is the transactions CSV itself,
# which was populated by categorize_merchants.py during data preparation.
# This map is a safety net, not the primary classification engine.
_SPEND_TYPE_FALLBACK: dict[str, str] = {
    "Housing":        "Necessary",
    "Groceries":      "Necessary",
    "Utilities":      "Necessary",
    "Insurance":      "Necessary",
    "Medical":        "Necessary",
    "Gas":            "Necessary",
    "Remittance":     "Necessary",
    "Auto":           "Necessary",
    "Cash":           "Necessary",
    "Loan":           "Necessary",
    "Shipping":       "Necessary",
    "Government":     "Necessary",
    "Tax Preparation":"Necessary",
    "Professional Services": "Necessary",
    "Shopping":       "Avoidable",
    "Dining Out":     "Avoidable",
    "Entertainment":  "Avoidable",
    "Subscriptions":  "Avoidable",
    "Personal Care":  "Avoidable",
}


def _backfill_spend_type(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill spend_type only where it is missing or blank.
    Rows with an existing spend_type value are never modified.
    """
    df = df.copy()
    if "spend_type" not in df.columns:
        df["spend_type"] = pd.NA

    missing_mask = (
        df["spend_type"].isna()
        | (df["spend_type"].astype(str).str.strip() == "")
    )
    rows_to_fill = missing_mask.sum()
    if rows_to_fill > 0:
        df.loc[missing_mask, "spend_type"] = (
            df.loc[missing_mask, "category"].map(_SPEND_TYPE_FALLBACK)
        )
        df["spend_type"] = df["spend_type"].fillna("Uncategorized")
        logger.debug("Backfilled spend_type for %d row(s)", rows_to_fill)

    return df
