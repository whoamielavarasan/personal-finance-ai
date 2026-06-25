"""
engineering.py
--------------
Feature engineering pipeline: transforms clean transaction-level data
into a monthly feature matrix suitable for ML model training and inference.

Pipeline stages:
    1. extract_date_features()  — decompose datetime into usable integers
    2. build_monthly_features() — aggregate transactions into monthly rows
    3. add_lag_features()       — add previous-month values per feature
    4. add_rolling_features()   — add 3-month moving average
    5. build_feature_matrix()   — separate X (inputs) and y (target)

Critical design decision — multi-year grouping:
    All monthly aggregation uses dt.to_period("M") (e.g. 2025-01, 2026-01)
    instead of dt.month (1–12). Grouping by month number alone silently
    merges January 2025 with January 2026 into a single row, producing
    subtly wrong training data that no error message would surface.
    This bug only appears with real multi-year datasets. See the
    docstring of build_monthly_features() for the full explanation.
"""

import pandas as pd
import numpy as np

from src.infrastructure.logger import get_logger
from src.infrastructure.config import FEATURE_COLS

logger = get_logger(__name__)


def extract_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Decompose the datetime column into integer/boolean features.

    All features are derived from df["date"] which must already be
    datetime64 (guaranteed by the ingestion pipeline).

    Features added:
        year        — calendar year (2025, 2026)
        month       — calendar month number 1–12 (seasonality signal)
        month_name  — human-readable month name (display only, not for ML)
        day         — calendar day 1–31
        day_of_week — 0=Monday … 6=Sunday (categorical: needs encoding)
        day_name    — human-readable day name (display only, not for ML)
        is_weekend  — True if Saturday or Sunday

    Args:
        df: Clean transaction DataFrame with a datetime64 'date' column.

    Returns:
        pd.DataFrame: Original DataFrame with 7 new date columns appended.
    """
    df = df.copy()
    df["year"]        = df["date"].dt.year
    df["month"]       = df["date"].dt.month
    df["month_name"]  = df["date"].dt.month_name()
    df["day"]         = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_name"]    = df["date"].dt.day_name()
    df["is_weekend"]  = df["day_of_week"].isin([5, 6])
    logger.debug("Date features extracted")
    return df


def build_monthly_features(
    df: pd.DataFrame,
    drop_partial_last_month: bool = True,
) -> pd.DataFrame:
    """
    Aggregate individual transactions into one summary row per calendar month.

    This is the single most important function in the feature pipeline.
    It transforms 700+ individual transaction rows into ~17 monthly rows,
    each containing summary statistics that the ML model trains on.

    Multi-year grouping fix:
        Uses dt.to_period("M") to create values like '2025-01' and '2026-01'
        as DISTINCT period objects. Without this, both months would be
        grouped as integer 1 and merged into a single row — silently
        doubling the spend for January and losing 12 months of training
        signal. This bug was discovered by comparing groupby("month") vs
        groupby("year_month") value counts on the real dataset:
            month=1 → 73 transactions (wrong: two Januaries merged)
            year_month=2025-01 → 35 transactions (correct)
            year_month=2026-01 → 38 transactions (correct)

    Partial month handling:
        The most recent calendar month in real bank export data is often
        incomplete (e.g. statement exported on June 9 only captures 7
        of June's ~40 transactions). Including this as a training row
        teaches the model "June is a low-spend month" when the reality
        is "June's data was cut off." The drop_partial_last_month flag
        removes this row when the last month has fewer than 50% of the
        median monthly transaction count.

    Args:
        df: Transaction DataFrame with date features already extracted.
        drop_partial_last_month: Drop the most recent month if its
            transaction count suggests it is incomplete.

    Returns:
        pd.DataFrame: Monthly summary table, one row per calendar month,
            sorted chronologically.
    """
    df = df.copy()
    df["year_month"] = df["date"].dt.to_period("M")

    monthly = (
        df.groupby("year_month")
        .agg(
            total_spend      =("amount", "sum"),
            avg_transaction  =("amount", "mean"),
            num_transactions =("amount", "count"),
            avoidable_spend  =("amount", lambda x:
                               x[df.loc[x.index, "spend_type"] == "Avoidable"].sum()),
            necessary_spend  =("amount", lambda x:
                               x[df.loc[x.index, "spend_type"] == "Necessary"].sum()),
            weekend_spend    =("amount", lambda x:
                               x[df.loc[x.index, "is_weekend"]].sum()),
        )
        .reset_index()
        .sort_values("year_month")
        .reset_index(drop=True)
    )

    # Retain month number as a plain integer seasonality feature.
    # year_month itself is a Period object that ML models cannot
    # consume directly — it is used for ordering only.
    monthly["month"] = monthly["year_month"].dt.month

    if drop_partial_last_month:
        monthly = _drop_partial_month(monthly, df)

    logger.info(
        "Monthly feature table: %d rows covering %s to %s",
        len(monthly),
        monthly["year_month"].min(),
        monthly["year_month"].max(),
    )
    return monthly


def _drop_partial_month(
    monthly: pd.DataFrame, raw_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Remove the most recent month if the data coverage is incomplete.

    Uses a date-based check: compares the latest transaction date in the
    raw data against the true last calendar day of that period. If the
    data does not reach the end of the calendar month, the month is
    partial and is dropped.

    This is more reliable than comparing transaction counts alone because
    it uses the actual calendar end-date rather than inferring completeness
    from volume (which varies legitimately between months).
    """
    if monthly.empty:
        return monthly

    last_period = monthly["year_month"].max()
    period_end  = last_period.to_timestamp(how="end").normalize()
    data_end    = raw_df["date"].max()

    if data_end < period_end:
        logger.info(
            "Dropping partial month %s (data through %s, period ends %s)",
            last_period, data_end.date(), period_end.date(),
        )
        monthly = monthly[monthly["year_month"] != last_period].reset_index(drop=True)

    return monthly


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add previous-month values for key spend metrics.

    A lag feature gives the model temporal awareness: "what happened
    last month" is a strong predictor of "what will happen this month"
    for recurring expenses (mortgage, utilities, insurance).

    .shift(1) moves every value DOWN by one row, so each row gains
    access to the prior row's values. The first row becomes NaN
    (no prior month exists) and is removed in build_feature_matrix().

    SQL equivalent: LAG(total_spend, 1) OVER (ORDER BY year_month)

    Args:
        df: Monthly feature DataFrame, chronologically sorted.

    Returns:
        pd.DataFrame: Monthly DataFrame with 3 new lag columns.
    """
    df = df.copy()
    df["lag_total_spend"]      = df["total_spend"].shift(1)
    df["lag_avg_transaction"]  = df["avg_transaction"].shift(1)
    df["lag_num_transactions"] = df["num_transactions"].shift(1)
    logger.debug("Lag features added")
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a 3-month rolling average of total spend.

    Rolling averages smooth out one-off spike months (e.g. a month
    with a large cash withdrawal) so the model sees the underlying
    spending trend rather than reacting to individual anomalies.

    window=3: average of this month plus the 2 prior months.
    min_periods=1: allow computation even with fewer than 3 prior months
        (relevant for the first 2 rows of the dataset).

    SQL equivalent:
        AVG(total_spend) OVER (ORDER BY year_month
                               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)

    Args:
        df: Monthly feature DataFrame with lag features already added.

    Returns:
        pd.DataFrame: Monthly DataFrame with rolling_3m_spend column.
    """
    df = df.copy()
    df["rolling_3m_spend"] = (
        df["total_spend"].rolling(window=3, min_periods=1).mean().round(2)
    )
    logger.debug("Rolling features added")
    return df


def build_feature_matrix(monthly_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Construct the (X, y) pair required by Scikit-Learn training functions.

    Target variable:
        next_month_spend = total_spend shifted UP by one row (.shift(-1))
        so each row's "answer" is the following month's actual spend.
        This teaches the model: "given this month's features, predict
        what next month's total will be."

    Row removal:
        - First row: lag values are NaN (no prior month). Removed.
        - Last row: next_month_spend is NaN (no following month). Removed.

    Args:
        monthly_df: Monthly feature DataFrame with lag and rolling features.

    Returns:
        Tuple[pd.DataFrame, pd.Series]: (X feature matrix, y target vector).
            Both have the same index and row count.

    Raises:
        ValueError: If the resulting X has fewer than 3 rows (too few for
            a meaningful train/test split).
    """
    monthly_df = monthly_df.copy()
    monthly_df["next_month_spend"] = monthly_df["total_spend"].shift(-1)

    # Drop rows where either the target or the first lag feature is NaN.
    monthly_df = monthly_df.dropna(subset=["next_month_spend", "lag_total_spend"])

    if len(monthly_df) < 3:
        raise ValueError(
            f"Only {len(monthly_df)} usable rows after dropping NaN edges. "
            "Need at least 3 for a meaningful train/test split. "
            "Add more historical data."
        )

    X = monthly_df[FEATURE_COLS]
    y = monthly_df["next_month_spend"]

    logger.info(
        "Feature matrix: %d rows × %d features | Target: next_month_spend",
        X.shape[0], X.shape[1],
    )
    return X, y


def run_full_feature_pipeline(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """
    Convenience function: run all feature engineering steps in sequence.

    Typical usage in CLI commands and tests:
        monthly, X, y = run_full_feature_pipeline(clean_df)

    Args:
        df: Clean transaction DataFrame (output of ingestion.load_and_clean).

    Returns:
        Tuple of (monthly_df, X, y):
            monthly_df — the monthly aggregation table (used for prediction)
            X          — feature matrix for training/evaluation
            y          — target vector for training/evaluation
    """
    df = extract_date_features(df)
    monthly = build_monthly_features(df)
    monthly = add_lag_features(monthly)
    monthly = add_rolling_features(monthly)
    X, y = build_feature_matrix(monthly)
    return monthly, X, y
