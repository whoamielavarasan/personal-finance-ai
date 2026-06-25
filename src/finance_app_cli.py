"""
finance_app_cli.py
------------------
Production CLI entrypoint for the Personal Finance AI application.

Architecture:
    This module is pure orchestration. It:
        1. Parses CLI arguments (argparse)
        2. Initialises logging and validates config
        3. Runs the data pipeline once
        4. Delegates each --flag to the appropriate service module
        5. Formats and prints results

    It contains NO business logic, NO ML code, and NO data manipulation.
    Every substantive operation is delegated to a service module in
    src/data/, src/features/, src/analytics/, src/models/, or src/insights/.

Usage:
    python -m src.finance_app_cli --report
    python -m src.finance_app_cli --predict
    python -m src.finance_app_cli --anomalies --threshold 3.0
    python -m src.finance_app_cli --retrain
    python -m src.finance_app_cli --retrain --report
    python -m src.finance_app_cli --data path/to/data.csv --report
"""

import argparse
import sys

from src.infrastructure.logger import setup_logging, get_logger
from src.infrastructure.config import (
    DATA_PATH, MODEL_PATH, LOG_PATH,
    DEFAULT_Z_THRESHOLD, FEATURE_COLS,
)

# Initialise logging before any other import so all modules
# that call get_logger() at import time find the root logger ready.
setup_logging(log_file=LOG_PATH)
logger = get_logger(__name__)

# Service layer imports — after logging is configured
from src.data.ingestion import load_and_clean
from src.features.engineering import run_full_feature_pipeline
from src.analytics.analytics import (
    get_category_summary,
    get_spend_type_summary,
    get_inefficiency_score,
    get_top_transactions,
    get_avoidable_transactions,
    get_monthly_trend,
)
from src.models.train import (
    split_data, train_random_forest,
    evaluate_model, save_model, load_model, model_exists,
)
from src.models.predict import predict_next_month, format_prediction_output
from src.insights.insights import detect_anomalies, generate_financial_insights


# ── Pipeline ──────────────────────────────────────────────────────────────────


def run_pipeline(data_path: str, model_path: str, force_retrain: bool) -> dict:
    """
    Execute the full data → features → model pipeline.

    Called once per CLI invocation. All subsequent commands share
    the same artifacts (df, monthly, rf_model, rf_mae) without
    rerunning the pipeline.

    Args:
        data_path:     Path to the transactions CSV.
        model_path:    Path to save/load the .joblib model file.
        force_retrain: If True, retrain even if a saved model exists.

    Returns:
        dict: Pipeline artifacts — df, monthly, rf_model, rf_mae.
    """
    logger.info("=== Pipeline start ===")

    # Data layer
    df = load_and_clean(data_path)

    # Feature layer
    monthly, X, y = run_full_feature_pipeline(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Model layer: load or retrain
    if model_exists(model_path) and not force_retrain:
        logger.info("Loading saved model (use --retrain to force retraining)")
        rf_model = load_model(model_path)
        rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest (loaded)")
    else:
        logger.info("Training new Random Forest model")
        rf_model = train_random_forest(X_train, y_train)
        rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest")
        save_model(rf_model, model_path)

    logger.info("=== Pipeline complete ===")

    return {
        "df":       df,
        "monthly":  monthly,
        "rf_model": rf_model,
        "rf_mae":   rf_results["mae"],
    }


# ── CLI Command Handlers ──────────────────────────────────────────────────────

SEP = "=" * 65


def cmd_report(artifacts: dict) -> None:
    """Print the full financial intelligence report."""
    df       = artifacts["df"]
    monthly  = artifacts["monthly"]
    rf_model = artifacts["rf_model"]
    rf_mae   = artifacts["rf_mae"]

    prediction = predict_next_month(rf_model, monthly)
    pred_out   = format_prediction_output(prediction, rf_mae)
    cat_summary = get_category_summary(df)
    score       = get_inefficiency_score(df)

    print(f"\n{SEP}")
    print("       PERSONAL FINANCE — INTELLIGENCE REPORT")
    print(SEP)

    print("\n[ 1. CATEGORY BREAKDOWN ]")
    print(cat_summary.to_string(index=False))

    print("\n[ 2. NECESSARY vs AVOIDABLE ]")
    print(get_spend_type_summary(df).to_string(index=False))

    print("\n[ 3. EFFICIENCY SCORE ]")
    for k, v in score.items():
        print(f"  {k:<22}: {v}")

    print("\n[ 4. MONTHLY TRENDS ]")
    trends = get_monthly_trend(monthly)
    for k, v in trends.items():
        print(f"  {k:<25}: {v}")

    print("\n[ 5. TOP 5 TRANSACTIONS ]")
    print(get_top_transactions(df, n=5).to_string(index=False))

    print("\n[ 6. ANOMALOUS TRANSACTIONS (z-score > 2.0) ]")
    anomalies = detect_anomalies(df)
    if anomalies.empty:
        print("  No anomalous transactions detected.")
    else:
        print(f"  {len(anomalies)} flagged:\n")
        print(anomalies.to_string(index=False))

    print("\n[ 7. TOP AVOIDABLE TRANSACTIONS ]")
    avoidable = get_avoidable_transactions(df).head(10)
    if avoidable.empty:
        print("  No avoidable transactions found.")
    else:
        print(avoidable.to_string(index=False))

    print("\n[ 8. NEXT MONTH PREDICTION ]")
    print(f"  Predicted spend:  ${pred_out['predicted_spend']:,.2f}")
    print(f"  Margin of error: ±${pred_out['margin_of_error']:,.2f}")
    print(f"  Expected range:   ${pred_out['range_low']:,.2f} — ${pred_out['range_high']:,.2f}")

    print("\n[ 9. AI-GENERATED INSIGHTS ]")
    logger.info("Requesting AI insights from Anthropic API")
    insights = generate_financial_insights(cat_summary, score, prediction, rf_mae)
    print(insights)

    print(f"\n{SEP}\n")


def cmd_predict(artifacts: dict) -> None:
    """Print the next-month spend prediction."""
    prediction = predict_next_month(artifacts["rf_model"], artifacts["monthly"])
    pred_out   = format_prediction_output(prediction, artifacts["rf_mae"])

    print(f"\n{'=' * 50}")
    print("   NEXT MONTH SPEND PREDICTION")
    print(f"{'=' * 50}")
    print(f"  Predicted spend:  ${pred_out['predicted_spend']:,.2f}")
    print(f"  Margin of error: ±${pred_out['margin_of_error']:,.2f}")
    print(f"  Expected range:   ${pred_out['range_low']:,.2f} — ${pred_out['range_high']:,.2f}")
    print(f"{'=' * 50}\n")


def cmd_anomalies(artifacts: dict, threshold: float) -> None:
    """Print anomalous transactions at the given z-score threshold."""
    anomalies = detect_anomalies(artifacts["df"], z_threshold=threshold)

    print(f"\n{'=' * 60}")
    print(f"   ANOMALOUS TRANSACTIONS (z-score > {threshold})")
    print(f"{'=' * 60}")
    if anomalies.empty:
        print(f"  No anomalous transactions at threshold {threshold}.")
    else:
        print(f"  {len(anomalies)} flagged:\n")
        print(anomalies.to_string(index=False))
    print(f"{'=' * 60}\n")


# ── Argument Parser ───────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    """Define and return the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="finance_app_cli",
        description="Personal Finance AI — Analysis & Prediction Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.finance_app_cli --report
  python -m src.finance_app_cli --predict
  python -m src.finance_app_cli --anomalies
  python -m src.finance_app_cli --anomalies --threshold 3.0
  python -m src.finance_app_cli --retrain
  python -m src.finance_app_cli --retrain --report
  python -m src.finance_app_cli --data data/transactions_mock.csv --report
        """,
    )

    # Action flags — presence = True, absence = False (store_true)
    parser.add_argument("--report",    action="store_true",
                        help="Full financial intelligence report")
    parser.add_argument("--predict",   action="store_true",
                        help="Next month spend prediction")
    parser.add_argument("--anomalies", action="store_true",
                        help="Show anomalous transactions")
    parser.add_argument("--retrain",   action="store_true",
                        help="Force model retraining from scratch")

    # Value flags — accept a user-supplied value
    parser.add_argument("--threshold", type=float, default=DEFAULT_Z_THRESHOLD,
                        help=f"Z-score anomaly threshold (default: {DEFAULT_Z_THRESHOLD})")
    parser.add_argument("--data",  type=str, default=DATA_PATH,
                        help=f"Path to transactions CSV (default: {DATA_PATH})")
    parser.add_argument("--model", type=str, default=MODEL_PATH,
                        help=f"Path to model file (default: {MODEL_PATH})")

    return parser


# ── Entrypoint ────────────────────────────────────────────────────────────────


def main() -> None:
    """
    Main entrypoint: parse arguments, run pipeline, execute commands.

    Exit codes:
        0 — success
        1 — user error (bad arguments, missing file)
        2 — runtime error (pipeline failure, unhandled exception)
    """
    parser = build_parser()
    args   = parser.parse_args()

    # Show help and exit cleanly if no action flag is provided.
    # Without this guard, the pipeline would run silently and produce
    # no output — a confusing experience for the user.
    if not any([args.report, args.predict, args.anomalies, args.retrain]):
        parser.print_help()
        print("\n[HINT] Try: python -m src.finance_app_cli --report")
        sys.exit(0)

    try:
        artifacts = run_pipeline(
            data_path=args.data,
            model_path=args.model,
            force_retrain=args.retrain,
        )
    except FileNotFoundError as exc:
        logger.error("Data file not found: %s", exc)
        print(f"\n[ERROR] {exc}")
        sys.exit(1)
    except ValueError as exc:
        logger.error("Pipeline configuration error: %s", exc)
        print(f"\n[ERROR] {exc}")
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected pipeline error: %s", exc)
        print(f"\n[ERROR] Unexpected error: {exc}")
        sys.exit(2)

    # Execute requested commands — multiple flags can be combined.
    # --retrain alone (without --predict or --report) is valid:
    # it retrains and saves the model, then exits.
    if args.predict:
        cmd_predict(artifacts)

    if args.anomalies:
        cmd_anomalies(artifacts, threshold=args.threshold)

    if args.report:
        cmd_report(artifacts)


if __name__ == "__main__":
    main()
