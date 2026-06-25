"""
train.py
--------
ML model training, evaluation, and persistence.

Responsibility: Accept a feature matrix (X, y), train a Random Forest
Regressor, evaluate it on held-out test data, and persist the trained
model to disk via joblib.

Design decisions:
- train_test_split uses shuffle=False (mandatory for time series data).
  Shuffling would allow future months to appear in training, teaching the
  model on information it should not have access to at prediction time
  (data leakage).
- random_state=42 ensures reproducible results: the same training data
  always produces the same model, making debugging and comparison reliable.
- Model evaluation metrics (MAE, RMSE) are returned as a dict so the
  CLI can display them and they can be asserted against in tests.
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

from src.infrastructure.logger import get_logger
from src.infrastructure.config import RF_N_ESTIMATORS, RF_RANDOM_STATE

logger = get_logger(__name__)


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split feature matrix and target into train and test sets.

    shuffle=False is mandatory here: this is time-series data.
    The train set must always precede the test set chronologically.
    Shuffling would create data leakage (training on the future
    to predict the past), producing artificially inflated accuracy
    that collapses when the model is used on real future data.

    Args:
        X:         Feature matrix (one row per calendar month).
        y:         Target vector (next_month_spend).
        test_size: Fraction of rows reserved for testing (default 20%).

    Returns:
        Tuple: (X_train, X_test, y_train, y_test)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )
    logger.info(
        "Train/test split: %d training rows, %d test rows",
        len(X_train), len(X_test),
    )
    return X_train, X_test, y_train, y_test


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestRegressor:
    """
    Fit a Random Forest Regressor to the training data.

    Random Forest builds n_estimators=100 independent decision trees,
    each trained on a random subset of the data, then averages their
    predictions. The ensemble approach reduces overfitting compared to
    a single decision tree and handles moderate multicollinearity
    better than Linear Regression.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.

    Returns:
        RandomForestRegressor: Fitted model, ready for .predict().
    """
    logger.info(
        "Training Random Forest (n_estimators=%d, random_state=%d)",
        RF_N_ESTIMATORS, RF_RANDOM_STATE,
    )
    model = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        random_state=RF_RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    logger.info("Random Forest training complete")
    return model


def train_linear_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> LinearRegression:
    """
    Fit an Ordinary Least Squares Linear Regression model.

    Linear Regression is interpretable (each coefficient directly
    represents the dollar impact of a one-unit change in that feature)
    but sensitive to multicollinearity. Included as a comparison baseline.

    Args:
        X_train: Training feature matrix.
        y_train: Training target vector.

    Returns:
        LinearRegression: Fitted model.
    """
    logger.info("Training Linear Regression baseline")
    model = LinearRegression()
    model.fit(X_train, y_train)
    logger.info("Linear Regression training complete")
    return model


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "Model",
) -> dict:
    """
    Evaluate a fitted model on held-out test data.

    Metrics:
        MAE  (Mean Absolute Error)  — average dollar miss, equally weighted.
        RMSE (Root Mean Squared Error) — average dollar miss with large
             errors penalised quadratically (RMSE >> MAE indicates outlier
             prediction failures).

    Args:
        model:      Any fitted Scikit-Learn regressor with a .predict() method.
        X_test:     Test feature matrix.
        y_test:     True target values for the test set.
        model_name: Label used in log messages.

    Returns:
        dict: Keys — model (str), mae (float), rmse (float),
              predictions (list[float]), actuals (list[float]).
    """
    predictions = model.predict(X_test)
    mae  = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5

    logger.info(
        "%s — MAE: $%.2f | RMSE: $%.2f", model_name, mae, rmse
    )

    comparison = pd.DataFrame({
        "actual":    y_test.values,
        "predicted": predictions.round(2),
        "error":     (y_test.values - predictions).round(2),
    })
    logger.debug("Predictions:\n%s", comparison.to_string(index=False))

    return {
        "model":       model_name,
        "mae":         round(mae, 2),
        "rmse":        round(rmse, 2),
        "predictions": predictions.round(2).tolist(),
        "actuals":     y_test.values.tolist(),
    }


def save_model(model, filepath: str) -> None:
    """
    Serialise a fitted Scikit-Learn model to disk using joblib.

    joblib is preferred over pickle for Scikit-Learn models because
    it handles large NumPy arrays (the decision tree node arrays in a
    Random Forest) more efficiently in both time and disk space.

    The saved .joblib file contains the complete trained model state:
    all 100 decision trees, their split thresholds and leaf values.
    Loading the file produces an object byte-for-byte identical to the
    original, guaranteeing that predictions are deterministic across
    sessions, machines, and future runs.

    Args:
        model:    Fitted Scikit-Learn estimator.
        filepath: Destination path for the .joblib file.

    Raises:
        OSError: If the directory does not exist or is not writable.
    """
    joblib.dump(model, filepath)
    logger.info("Model saved: %s", filepath)


def load_model(filepath: str):
    """
    Deserialise a previously saved model from disk.

    After loading, the returned object behaves identically to the
    original fitted model — .predict() can be called immediately
    without any retraining.

    Args:
        filepath: Path to a .joblib file produced by save_model().

    Returns:
        The deserialised Scikit-Learn estimator.

    Raises:
        FileNotFoundError: If the file does not exist at filepath.
    """
    import os
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Model file not found: {filepath}. "
            "Run with --retrain to train and save a new model."
        )
    model = joblib.load(filepath)
    logger.info("Model loaded: %s", filepath)
    return model


def model_exists(filepath: str) -> bool:
    """Return True if a saved model file exists at filepath."""
    import os
    return os.path.exists(filepath)
