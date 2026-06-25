"""
insights.py
-----------
Anomaly detection and AI-generated financial insights.

Two distinct responsibilities kept in one module because both
serve the same purpose — surfacing non-obvious financial signals
that raw numbers don't make obvious:

    1. detect_anomalies()          — statistical outlier detection (z-score)
    2. generate_financial_insights() — AI text commentary via Anthropic API

The AI insights function degrades gracefully: if the API key is
missing or the network is unavailable, it returns a fallback string
rather than raising an exception. The rest of the report is unaffected.
"""

import pandas as pd

from src.infrastructure.logger import get_logger
from src.infrastructure.config import ANTHROPIC_API_KEY, DEFAULT_Z_THRESHOLD

logger = get_logger(__name__)


# ── Anomaly Detection ─────────────────────────────────────────────────────────


def detect_anomalies(
    df: pd.DataFrame,
    z_threshold: float = DEFAULT_Z_THRESHOLD,
) -> pd.DataFrame:
    """
    Flag individual transactions that are statistically unusual within
    their spending category using z-score analysis.

    Z-score formula: z = (amount - category_mean) / category_std

    Interpretation:
        z = 0    — exactly average for the category
        z = 2.0  — 2 standard deviations above average (~top 2.5%)
        z = 3.0  — 3 standard deviations above average (~top 0.1%)

    The threshold parameter lets the caller control sensitivity:
        Low threshold (e.g. 2.0)  — more flagged, noisier, broader review
        High threshold (e.g. 3.0) — fewer flagged, only the most extreme

    Important caveat: z-score measures RELATIVE unusualness within a
    category, not absolute dollar size. A $5,000 cash withdrawal in a
    category where $3,000-$4,000 withdrawals regularly occur may NOT be
    flagged (z < threshold) — while a $345 Amazon order in a category
    where most orders are $15-50 WILL be flagged (z > threshold).

    Single-member categories (std = NaN) are treated with fillna(1):
        z = (amount - amount) / 1 = 0  — never flagged, which is correct
        since "unusualness" requires at least two data points to measure.

    SQL equivalent:
        SELECT *, (amount - AVG(amount) OVER (PARTITION BY category)) /
                  NULLIF(STDDEV(amount) OVER (PARTITION BY category), 0)
                  AS z_score
        FROM transactions
        WHERE z_score > {z_threshold};

    Args:
        df:          Clean transaction DataFrame.
        z_threshold: Minimum z-score to flag as anomalous.

    Returns:
        pd.DataFrame: Flagged transactions sorted by z_score descending.
            Columns: date, description, amount, category, spend_type, z_score.
    """
    df = df.copy()

    # .transform() broadcasts the group-level statistic back to every
    # individual row — SQL OVER (PARTITION BY category) equivalent.
    # .agg() would return one row per group (GROUP BY equivalent),
    # which would require a subsequent join to align with the original rows.
    df["cat_mean"] = df.groupby("category")["amount"].transform("mean")
    df["cat_std"]  = (
        df.groupby("category")["amount"]
        .transform("std")
        .fillna(1)  # single-member categories: avoid division by zero
    )
    df["z_score"] = ((df["amount"] - df["cat_mean"]) / df["cat_std"]).round(2)

    anomalies = (
        df[df["z_score"] > z_threshold]
        [["date", "description", "amount", "category", "spend_type", "z_score"]]
        .sort_values("z_score", ascending=False)
        .reset_index(drop=True)
    )

    logger.info(
        "Anomaly detection (threshold=%.1f): %d flagged out of %d transactions",
        z_threshold, len(anomalies), len(df),
    )
    return anomalies


# ── AI Insights ───────────────────────────────────────────────────────────────


def generate_financial_insights(
    category_summary: pd.DataFrame,
    inefficiency_score: dict,
    predicted_next_month: float,
    rf_mae: float,
) -> str:
    """
    Generate AI-powered financial insights by calling the Anthropic API.

    Sends real spending data (category totals, efficiency score, ML
    prediction) as structured context to Claude, requesting specific,
    data-grounded recommendations rather than generic financial advice.

    Degrades gracefully: returns a descriptive fallback string if the
    API key is absent or if any network/API error occurs. The fallback
    is clearly labelled so the caller knows insights were unavailable.

    Args:
        category_summary:     DataFrame from analytics.get_category_summary().
        inefficiency_score:   Dict from analytics.get_inefficiency_score().
        predicted_next_month: Float from predict.predict_next_month().
        rf_mae:               Model MAE, used to frame prediction confidence.

    Returns:
        str: AI-generated insight text, or a fallback message on failure.
    """
    if not ANTHROPIC_API_KEY:
        logger.warning("ANTHROPIC_API_KEY not set — AI insights unavailable")
        return (
            "[AI Insights unavailable] Set ANTHROPIC_API_KEY in your "
            ".env file to enable personalised financial commentary."
        )

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

        category_text = category_summary[
            ["category", "spend_type", "total_spend", "pct_of_total"]
        ].to_string(index=False)

        prompt = f"""
You are a personal finance advisor analysing real spending data.

CATEGORY BREAKDOWN (18 months):
{category_text}

EFFICIENCY METRICS:
- Total spend:        ${inefficiency_score['total_spend']:,.2f}
- Necessary spend:    ${inefficiency_score['necessary_spend']:,.2f}
- Avoidable spend:    ${inefficiency_score['avoidable_spend']:,.2f}
- Inefficiency score: {inefficiency_score['inefficiency_pct']}%
- Verdict:            {inefficiency_score['verdict']}

ML PREDICTION:
- Predicted next month spend: ${predicted_next_month:,.2f}
- Model margin of error (MAE): ${rf_mae:,.2f}
- Expected range: ${predicted_next_month - rf_mae:,.2f} — ${predicted_next_month + rf_mae:,.2f}

Provide:
1. Three specific, actionable insights grounded in these exact numbers
2. The single biggest financial risk visible in this data
3. One concrete recommendation to reduce the inefficiency score
4. One sentence: honest assessment of this ML prediction's reliability

Be direct and data-specific. Avoid generic budgeting advice.
"""
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}],
        )
        logger.info("AI insights generated successfully")
        return response.content[0].text

    except Exception as exc:  # noqa: BLE001
        # Broad catch is intentional: network errors, auth failures,
        # rate limits, and API changes should all degrade gracefully
        # rather than crashing the report.
        logger.warning("AI insights failed: %s", exc)
        return (
            f"[AI Insights temporarily unavailable — {type(exc).__name__}] "
            "The financial report above remains fully accurate."
        )
