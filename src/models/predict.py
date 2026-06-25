"""
predict.py
----------
Next-month spend prediction using a trained model.

Responsibility: Given a trained model and the monthly feature table,
produce a forward-looking prediction for the next calendar month.

This is the only module that uses a trained model to predict on
genuinely unseen data (the most recent complete month, whose
"next month" has not yet occurred in the dataset).
"""

import pandas as pd

from src.infrastructure.logger import get_logger
from src.infrastructure.config import FEATURE_COLS

logger = get_logger(__name__)


def predict_next_month(model, monthly_df: pd.DataFrame) -> float:
    """
    Predict total spend for the upcoming calendar month.

    Uses the LAST row of the monthly feature table as input — this
    represents the most recent complete month of data, whose subsequent
    month is what we want to predict.

    Why iloc[[-1]] (double brackets) instead of iloc[-1]:
        iloc[-1]   returns a Series (1-dimensional), shape (9,).
        iloc[[-1]] returns a DataFrame (2-dimensional), shape (1, 9).
        model.predict() requires a 2D input: rows = samples,
        columns = features. A 1D Series is ambiguous (is it one sample
        with 9 features, or 9 samples with 1 feature each?). The double
        bracket forces unambiguous 2D shape.

    Args:
        model:      A fitted Scikit-Learn regressor with a .predict() method.
        monthly_df: Monthly feature DataFrame produced by the feature pipeline.

    Returns:
        float: Predicted total spend for next month, rounded to 2 dp.

    Raises:
        ValueError: If monthly_df contains no rows or is missing feature cols.
    """
    if monthly_df.empty:
        raise ValueError("monthly_df is empty — cannot generate a prediction.")

    missing_cols = set(FEATURE_COLS) - set(monthly_df.columns)
    if missing_cols:
        raise ValueError(
            f"monthly_df is missing required feature columns: {sorted(missing_cols)}"
        )

    # Extract the last row as a single-row DataFrame (2D, shape (1, 9))
    latest_row = monthly_df[FEATURE_COLS].iloc[[-1]]

    prediction = model.predict(latest_row)[0]
    result = round(float(prediction), 2)

    logger.info("Next-month spend prediction: $%.2f", result)
    return result


def format_prediction_output(prediction: float, mae: float) -> dict:
    """
    Format a raw prediction value into a display-ready dict.

    Args:
        prediction: Raw predicted spend from predict_next_month().
        mae:        Model MAE used as the margin of error.

    Returns:
        dict: Keys — predicted_spend, margin_of_error,
              range_low, range_high (all floats).
    """
    return {
        "predicted_spend":  prediction,
        "margin_of_error":  mae,
        "range_low":        round(prediction - mae, 2),
        "range_high":       round(prediction + mae, 2),
    }
