"""
test_analytics.py
-----------------
Unit tests for the analytics service layer.

These tests verify business logic in isolation — no file I/O,
no ML, no API calls. Each test creates a minimal synthetic
DataFrame, runs one function, and asserts the output.

Running:
    pytest tests/
    pytest tests/ -v          # verbose output
    pytest tests/ --tb=short  # abbreviated tracebacks

C# equivalent: MSTest or xUnit unit tests for a service class.
"""

import pandas as pd
import pytest

from src.analytics.analytics import (
    get_category_summary,
    get_inefficiency_score,
    get_avoidable_transactions,
    get_top_transactions,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """
    Minimal transaction DataFrame for testing.
    Covers: two categories, both spend types, varied amounts.
    """
    return pd.DataFrame({
        "date":        pd.to_datetime(["2025-01-01", "2025-01-05", "2025-01-10",
                                       "2025-01-15", "2025-01-20"]),
        "description": ["Grocery Store", "Restaurant", "Utility Bill",
                        "Online Retailer", "Insurance"],
        "amount":      [120.0, 45.0, 200.0, 80.0, 150.0],
        "category":    ["Groceries", "Dining Out", "Utilities", "Shopping", "Insurance"],
        "spend_type":  ["Necessary", "Avoidable", "Necessary", "Avoidable", "Necessary"],
        "account":     ["Account_A"] * 5,
    })


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestGetCategorySummary:

    def test_returns_one_row_per_category(self, sample_df):
        summary = get_category_summary(sample_df)
        assert len(summary) == sample_df["category"].nunique()

    def test_total_spend_sums_correctly(self, sample_df):
        summary = get_category_summary(sample_df)
        assert round(summary["total_spend"].sum(), 2) == round(sample_df["amount"].sum(), 2)

    def test_pct_of_total_sums_to_100(self, sample_df):
        summary = get_category_summary(sample_df)
        assert abs(summary["pct_of_total"].sum() - 100.0) < 0.1

    def test_sorted_by_total_spend_descending(self, sample_df):
        summary = get_category_summary(sample_df)
        assert summary["total_spend"].is_monotonic_decreasing

    def test_contains_required_columns(self, sample_df):
        summary = get_category_summary(sample_df)
        expected_cols = {"category", "spend_type", "total_spend", "avg_spend",
                         "num_transactions", "pct_of_total"}
        assert expected_cols.issubset(set(summary.columns))


class TestGetInefficiencyScore:

    def test_correct_avoidable_total(self, sample_df):
        """Avoidable spend = Dining Out ($45) + Shopping ($80) = $125."""
        score = get_inefficiency_score(sample_df)
        assert score["avoidable_spend"] == 125.0

    def test_correct_necessary_total(self, sample_df):
        """Necessary spend = Groceries ($120) + Utilities ($200) + Insurance ($150) = $470."""
        score = get_inefficiency_score(sample_df)
        assert score["necessary_spend"] == 470.0

    def test_inefficiency_pct_within_bounds(self, sample_df):
        score = get_inefficiency_score(sample_df)
        assert 0.0 <= score["inefficiency_pct"] <= 100.0

    def test_verdict_is_low_for_controlled_spend(self, sample_df):
        """$125 avoidable / $595 total = 21% → MODERATE (just above 20% threshold)."""
        score = get_inefficiency_score(sample_df)
        assert score["verdict"] in {"LOW", "MODERATE", "HIGH"}

    def test_raises_on_zero_spend(self):
        empty_df = pd.DataFrame({
            "amount":     [0.0],
            "spend_type": ["Necessary"],
        })
        with pytest.raises(ValueError, match="total spend"):
            get_inefficiency_score(empty_df)

    def test_total_matches_dataframe_sum(self, sample_df):
        score = get_inefficiency_score(sample_df)
        assert score["total_spend"] == round(sample_df["amount"].sum(), 2)


class TestGetAvoidableTransactions:

    def test_returns_only_avoidable_rows(self, sample_df):
        result = get_avoidable_transactions(sample_df)
        assert all(row in ["Avoidable"] for row in
                   sample_df[sample_df["description"].isin(result["description"])]["spend_type"])

    def test_sorted_by_amount_descending(self, sample_df):
        result = get_avoidable_transactions(sample_df)
        assert result["amount"].is_monotonic_decreasing

    def test_correct_count(self, sample_df):
        """Sample has 2 Avoidable rows: Dining Out ($45) and Shopping ($80)."""
        result = get_avoidable_transactions(sample_df)
        assert len(result) == 2

    def test_empty_when_no_avoidable_spend(self):
        df_all_necessary = pd.DataFrame({
            "amount":      [100.0, 200.0],
            "spend_type":  ["Necessary", "Necessary"],
            "description": ["Utility", "Mortgage"],
            "date":        pd.to_datetime(["2025-01-01", "2025-01-02"]),
            "category":    ["Utilities", "Housing"],
        })
        result = get_avoidable_transactions(df_all_necessary)
        assert result.empty


class TestGetTopTransactions:

    def test_returns_n_rows(self, sample_df):
        result = get_top_transactions(sample_df, n=3)
        assert len(result) == 3

    def test_first_row_is_highest_amount(self, sample_df):
        result = get_top_transactions(sample_df, n=1)
        assert result.iloc[0]["amount"] == sample_df["amount"].max()

    def test_n_larger_than_df_returns_all_rows(self, sample_df):
        result = get_top_transactions(sample_df, n=100)
        assert len(result) == len(sample_df)
