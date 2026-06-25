"""
analytics.py
------------
Business logic for financial analytics and reporting.

Responsibility: Transform clean transaction data into meaningful financial
summaries, efficiency metrics, and trend signals. This module contains
no ML, no API calls, and no I/O — pure data transformation logic.

C# equivalent: a Domain Service layer containing business rules and
aggregation logic, separate from the data access and presentation layers.
"""

import pandas as pd

from src.infrastructure.logger import get_logger

logger = get_logger(__name__)


def get_category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate total and average spend per category, with % of total.

    SQL equivalent:
        SELECT category, spend_type,
               SUM(amount) AS total_spend,
               AVG(amount) AS avg_spend,
               COUNT(*) AS num_transactions,
               SUM(amount) * 100.0 / (SELECT SUM(amount) FROM t) AS pct_of_total
        FROM transactions
        GROUP BY category, spend_type
        ORDER BY total_spend DESC;

    Args:
        df: Clean transaction DataFrame with category and spend_type columns.

    Returns:
        pd.DataFrame: One row per category, sorted by total_spend descending.
    """
    total_all = df["amount"].sum()
    if total_all <= 0:
        logger.warning("Total spend is zero or negative — check input data")

    summary = (
        df.groupby(["category", "spend_type"])
        .agg(
            total_spend      =("amount", "sum"),
            avg_spend        =("amount", "mean"),
            num_transactions =("amount", "count"),
        )
        .reset_index()
        .assign(
            pct_of_total=lambda d: (d["total_spend"] / total_all * 100).round(2)
        )
        .sort_values("total_spend", ascending=False)
        .reset_index(drop=True)
    )
    logger.debug("Category summary computed: %d categories", len(summary))
    return summary


def get_spend_type_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise total spend split by Necessary vs Avoidable.

    Args:
        df: Clean transaction DataFrame.

    Returns:
        pd.DataFrame: Two or three rows (Necessary, Avoidable, Uncategorized)
            sorted by total_spend descending.
    """
    total_all = df["amount"].sum()
    return (
        df.groupby("spend_type")
        .agg(
            total_spend      =("amount", "sum"),
            num_transactions =("amount", "count"),
        )
        .reset_index()
        .assign(
            pct_of_total=lambda d: (d["total_spend"] / total_all * 100).round(2)
        )
        .sort_values("total_spend", ascending=False)
        .reset_index(drop=True)
    )


def get_inefficiency_score(df: pd.DataFrame) -> dict:
    """
    Compute a financial inefficiency score: avoidable spend as % of total.

    The score ranges from 0 (all spending is necessary) to 100 (all
    spending is avoidable). Verdicts:
        LOW      — score <= 20%  (well-controlled discretionary spend)
        MODERATE — 20% < score <= 40%
        HIGH     — score > 40%

    Args:
        df: Clean transaction DataFrame.

    Returns:
        dict: Keys: total_spend, necessary_spend, avoidable_spend,
              inefficiency_pct, verdict.

    Raises:
        ValueError: If total_spend is zero or negative.
    """
    total_spend = df["amount"].sum()
    if total_spend <= 0:
        raise ValueError(
            f"Cannot compute inefficiency score: total spend is {total_spend:.2f}. "
            "The DataFrame appears to contain no valid positive transactions."
        )

    avoidable_spend = df[df["spend_type"] == "Avoidable"]["amount"].sum()
    necessary_spend = df[df["spend_type"] == "Necessary"]["amount"].sum()
    score = round(avoidable_spend / total_spend * 100, 2)

    if score > 40:
        verdict = "HIGH"
    elif score > 20:
        verdict = "MODERATE"
    else:
        verdict = "LOW"

    logger.debug(
        "Inefficiency score: %.2f%% (%s)", score, verdict
    )
    return {
        "total_spend":      round(total_spend, 2),
        "necessary_spend":  round(necessary_spend, 2),
        "avoidable_spend":  round(avoidable_spend, 2),
        "inefficiency_pct": score,
        "verdict":          verdict,
    }


def get_top_transactions(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    Return the n most expensive individual transactions.

    SQL equivalent: SELECT TOP n * FROM transactions ORDER BY amount DESC;

    Args:
        df: Clean transaction DataFrame.
        n:  Number of rows to return (default 5).

    Returns:
        pd.DataFrame: Top n transactions sorted by amount descending.
    """
    cols = ["date", "description", "amount", "category", "spend_type"]
    return (
        df[cols]
        .sort_values("amount", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )


def get_avoidable_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return all Avoidable transactions sorted by amount descending.

    These represent the actionable savings opportunities — spending
    the user could theoretically reduce or eliminate.

    Args:
        df: Clean transaction DataFrame.

    Returns:
        pd.DataFrame: Avoidable transactions only, sorted by amount.
    """
    return (
        df[df["spend_type"] == "Avoidable"]
        [["date", "description", "amount", "category"]]
        .sort_values("amount", ascending=False)
        .reset_index(drop=True)
    )


def get_monthly_trend(monthly_df: pd.DataFrame) -> dict:
    """
    Derive trend signals from the monthly aggregation table.

    Trend classification uses a 3-month lookback window:
        INCREASING — most recent month > 3 months ago by more than 10%
        DECREASING — most recent month < 3 months ago by more than 10%
        STABLE     — within ±10% of the value 3 months ago

    Args:
        monthly_df: Monthly feature DataFrame (output of feature pipeline).

    Returns:
        dict: Trend signals including highest/lowest months, recent
              trend direction, and month-over-month change percentage.
    """
    if len(monthly_df) < 2:
        logger.warning("Fewer than 2 monthly rows — trend signals unavailable")
        return {}

    max_row = monthly_df.loc[monthly_df["total_spend"].idxmax()]
    min_row = monthly_df.loc[monthly_df["total_spend"].idxmin()]

    # 3-month trend
    last_3 = monthly_df.tail(3)["total_spend"].values
    if len(last_3) >= 2:
        if last_3[-1] > last_3[0] * 1.10:
            trend = "INCREASING"
        elif last_3[-1] < last_3[0] * 0.90:
            trend = "DECREASING"
        else:
            trend = "STABLE"
    else:
        trend = "UNKNOWN"

    recent = monthly_df.iloc[-1]["total_spend"]
    prior  = monthly_df.iloc[-2]["total_spend"]
    mom_change = round((recent - prior) / prior * 100, 1) if prior != 0 else 0.0

    return {
        "highest_month":        str(max_row["year_month"]),
        "highest_spend":        round(float(max_row["total_spend"]), 2),
        "lowest_month":         str(min_row["year_month"]),
        "lowest_spend":         round(float(min_row["total_spend"]), 2),
        "recent_trend":         trend,
        "mom_change_pct":       mom_change,
        "avg_monthly_spend":    round(monthly_df["total_spend"].mean(), 2),
        "median_monthly_spend": round(monthly_df["total_spend"].median(), 2),
    }
