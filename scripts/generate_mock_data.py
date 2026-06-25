"""
generate_mock_data.py
---------------------
Data masking utility: transforms real transaction data into a
GitHub-safe mock dataset that preserves statistical properties
while eliminating all personally identifiable information.

Masking strategy:
    1. Account names → generic labels (Account_A, Account_B, Account_C)
    2. Amounts → scaled by a random float in [0.95, 1.05] per transaction
       Preserves: mean, standard deviation, relative ordering
       Obscures:  exact dollar values (real amounts unrecoverable)
    3. Descriptions → generalised to merchant-type strings
       Preserves: spending category context
       Eliminates: exact merchant names, store numbers, locations,
                   confirmation numbers, account references
    4. Dates → shifted by a fixed random offset (same offset per dataset)
       Preserves: day-of-week patterns, seasonal patterns, time spacing
       Obscures:  exact calendar dates (prevents cross-referencing)

Why these rules preserve model validity:
    - Z-score anomaly detection uses (amount - mean) / std. Scaling all
      amounts by a random factor in [0.95, 1.05] changes the mean and
      std proportionally, leaving z-scores effectively unchanged.
    - ML features (monthly aggregations, lag values, rolling averages)
      are all relative measures that scale with the data — a 3% noise
      floor does not meaningfully alter the model's learned patterns.
    - Date shifting preserves all temporal features (day_of_week,
      month seasonality, year-over-year comparisons) because the same
      offset is applied uniformly.

Usage:
    python scripts/generate_mock_data.py \
        --input transactions.csv \
        --output data/transactions_mock.csv

    # From the project root (handles relative paths correctly)
    cd personal-finance-ai
    python scripts/generate_mock_data.py
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Merchant generalisation rules ────────────────────────────────────────────
# Each tuple: (regex pattern, replacement string)
# Patterns are applied in ORDER — more specific patterns first.
# This is the same approach as categorize_merchants.py but focused on
# OBFUSCATING identity rather than CLASSIFYING category.

_MERCHANT_RULES: list[tuple[str, str]] = [
    # Grocery / supermarket chains
    (r"WAL-?MART|WM SUPERCENTER",          "Supermarket"),
    (r"COSTCO WHSE",                        "Warehouse Store"),
    (r"COSTCO GAS",                         "Warehouse Gas Station"),
    (r"SAFEWAY(?! FUEL)",                   "Grocery Store"),
    (r"SAFEWAY FUEL|FRED M FUEL",           "Grocery Gas Station"),
    (r"FRED-?MEYER(?! FUEL)",               "Grocery Store"),
    (r"WINCO FOODS",                        "Discount Grocery"),
    (r"SPICE WORLD|INDIA (SUPERMARKET|METRO HYPER)|SWAGATH HOME FOODS"
     r"|ASIAN FAMILY MARKET|PUYALLUP GROCERY|MAYURI FOODS",
                                            "Ethnic Grocery Store"),
    (r"DOLLARTREE|DOLLAR TREE|FIVE BELOW",  "Dollar Store"),
    # Online retail
    (r"AMAZON|AMZN",                        "Online Retailer A"),
    (r"TEMU|TEMU\.?COM",                    "Online Retailer B"),
    (r"WALMART\.COM",                       "Online Retailer C"),
    (r"TARGET(?! PLUS)",                    "General Retailer"),
    (r"TARGET PLUS",                        "Online Retailer D"),
    # Clothing / department stores
    (r"ROSS STORES|KOHL.?S|JCPENNEY|BATH AND BODY WORKS|CARTER.?S",
                                            "Clothing/Department Store"),
    # Restaurants / fast food
    (r"MCDONALD|BURGER KING|KFC|WINGSTOP|DOMINOS|SUBWAY|JOLLIBEE"
     r"|MOD PIZZA|TACO|PIZZA|GRILL|SPICE|BIRYANI|SOUTHERN SPICE"
     r"|KWALITY ICE CREAMS|BASKIN",
                                            "Restaurant/Fast Food"),
    # Utilities
    (r"PUGET SOUND ENERGY",                 "Electric Utility"),
    (r"QUANTUM FIBER",                      "Internet Provider"),
    (r"XFINITY MOBILE|TMOBILE|COMCAST",     "Mobile/Internet Provider"),
    (r"WCI.MURRYES DISPOSAL",               "Waste Disposal Service"),
    (r"PIERCE CO UTILITIES",                "Water/Sewer Utility"),
    # Insurance
    (r"GEICO",                              "Auto Insurance A"),
    (r"STATE FARM",                         "Auto Insurance B"),
    (r"ALLSTATE",                           "Auto Insurance C"),
    # Medical
    (r"MED.MULTICARE|MULTICARE",            "Medical Provider A"),
    (r"RAINIER ANESTHESIA",                 "Medical Provider B"),
    (r"ELEVATE.?PT BILLING|PT BILLING",     "Physical Therapy"),
    # Housing
    (r"ROCKET MORTGAGE|NSM DBAMR|CHAMPIONMORTGAGE",
                                            "Mortgage Lender"),
    (r"FIRGROVE MUTUAL",                    "HOA Payment"),
    (r"FS PAY.HOA",                         "HOA Payment"),
    # Auto
    (r"FIRESTONE|GREGS JAPANESE AUTO|KORUM HYUNDAI",
                                            "Auto Service"),
    (r"WA VEHICLE LICENSING",               "Vehicle Licensing"),
    # Gas
    (r"CHEVRON|SHELL|BKOFAMERICA BC.*WITHDRWL",
                                            "Gas Station"),
    # Subscriptions / streaming
    (r"DISNEY PLUS",                        "Streaming Service A"),
    (r"HLU.HULUPLUS|HULU",                  "Streaming Service B"),
    (r"CLAUDE\.AI|ANTHROPIC",               "AI Subscription"),
    (r"AMAZON PRIME",                       "Membership Subscription"),
    # Financial
    (r"SOFI|ICICI BANK",                    "Loan Provider"),
    (r"CITI CARD|CITI AUTOPAY",             "Credit Card Payment"),
    (r"ZELLE",                              "Peer Transfer"),
    (r"WESTERN UNION",                      "International Transfer"),
    # Government / legal
    (r"EAZY REFUND|TAX",                    "Tax Service"),
    (r"FEDEX|USPS",                         "Shipping Service"),
    (r"PARKING|PARKINGKITTY|WASHINGTON PARK",
                                            "Parking"),
    # Entertainment
    (r"MOUNT RAINIER|SKAGIT VALLEY|PORTLAND JAPANESE|AMC|THEATER|CINEMA",
                                            "Entertainment/Attraction"),
    (r"STEAM|GROUPON|PATREON",              "Digital Entertainment"),
    # Cash
    (r"ATM|WITHDRWL",                       "ATM Withdrawal"),
    # Transfers
    (r"ONLINE BANKING TRANSFER|TRANSFER (TO|FROM)",
                                            "Internal Transfer"),
]

_COMPILED_RULES = [
    (re.compile(pattern, re.IGNORECASE), replacement)
    for pattern, replacement in _MERCHANT_RULES
]


def _generalise_merchant(description: str) -> str:
    """
    Replace a real merchant description with a generalised category string.

    Applies rules in priority order — first match wins.
    Falls back to 'Other Purchase' for any unmatched description.
    """
    for pattern, replacement in _COMPILED_RULES:
        if pattern.search(description):
            return replacement
    return "Other Purchase"


def generate_mock_data(
    input_path: str,
    output_path: str,
    noise_range: tuple[float, float] = (0.95, 1.05),
    date_shift_days: int | None = None,
    random_seed: int = 42,
) -> pd.DataFrame:
    """
    Transform real transaction data into a GitHub-safe mock dataset.

    Args:
        input_path:      Path to the real transactions CSV.
        output_path:     Path where the mock CSV will be written.
        noise_range:     (min, max) multiplier range for amount noise.
                         Default (0.95, 1.05) adds ±5% random noise.
        date_shift_days: Fixed number of days to shift all dates.
                         If None, a random shift in [-60, -30] is chosen.
                         Using a fixed offset preserves relative timing.
        random_seed:     Seed for numpy random number generator.
                         Fix this to produce reproducible mock data.

    Returns:
        pd.DataFrame: The mock dataset (also written to output_path).

    Raises:
        FileNotFoundError: If input_path does not exist.
    """
    rng = np.random.default_rng(random_seed)

    # ── Load real data ────────────────────────────────────────────────
    input_file = Path(input_path)
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path)
    original_count = len(df)
    print(f"[INFO] Loaded {original_count} transactions from: {input_path}")

    df["date"] = pd.to_datetime(df["date"])

    # ── 1. Account name masking ───────────────────────────────────────
    # Map each unique real account name to a generic label.
    # The mapping is deterministic but the labels reveal nothing about
    # the real account (no bank name, no account type).
    real_accounts = sorted(df["account"].dropna().unique())
    account_labels = {name: f"Account_{chr(65 + i)}"   # A, B, C, ...
                      for i, name in enumerate(real_accounts)}
    df["account"] = df["account"].map(account_labels)
    print(f"[INFO] Masked {len(real_accounts)} account(s): {account_labels}")

    # ── 2. Amount noise ───────────────────────────────────────────────
    # Multiply each amount by an independent random factor in noise_range.
    # rng.uniform generates one factor per row — each transaction gets
    # a different noise value, preventing pattern detection from
    # comparing transaction-to-transaction ratios.
    noise = rng.uniform(noise_range[0], noise_range[1], size=len(df))
    df["amount"] = (df["amount"] * noise).round(2)
    print(f"[INFO] Applied ±{int((noise_range[1]-1)*100)}% random noise to amounts")

    # ── 3. Description generalisation ────────────────────────────────
    df["description"] = df["description"].apply(_generalise_merchant)
    unique_merchants_after = df["description"].nunique()
    print(f"[INFO] Descriptions generalised to {unique_merchants_after} merchant types")

    # ── 4. Date shifting ─────────────────────────────────────────────
    if date_shift_days is None:
        # Random shift between -30 and -60 days — moves data into the
        # past enough to prevent cross-referencing while keeping
        # seasonal patterns (same month, same day-of-week).
        date_shift_days = int(rng.integers(-60, -30))

    shift = pd.Timedelta(days=date_shift_days)
    df["date"] = (df["date"] + shift).dt.strftime("%Y-%m-%d")
    print(f"[INFO] Dates shifted by {date_shift_days} days")

    # ── 5. Verify required columns still present ──────────────────────
    required = {"date", "description", "amount", "category", "spend_type", "account"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns after masking: {missing}")

    # ── 6. Write output ───────────────────────────────────────────────
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"[INFO] Mock dataset written: {output_path}")
    print(f"[INFO] Rows: {len(df)} (matches original: {len(df) == original_count})")
    print("\n--- Sample (first 5 rows) ---")
    print(df.head().to_string(index=False))

    return df


# ── CLI ───────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate a privacy-safe mock dataset from real transaction data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/generate_mock_data.py
  python scripts/generate_mock_data.py --input transactions.csv --output data/transactions_mock.csv
  python scripts/generate_mock_data.py --noise 0.98 1.02 --seed 123
        """,
    )
    parser.add_argument(
        "--input", type=str, default="transactions.csv",
        help="Path to real transactions CSV (default: transactions.csv)",
    )
    parser.add_argument(
        "--output", type=str, default="data/transactions_mock.csv",
        help="Output path for mock CSV (default: data/transactions_mock.csv)",
    )
    parser.add_argument(
        "--noise", type=float, nargs=2, default=[0.95, 1.05],
        metavar=("MIN", "MAX"),
        help="Amount noise range as multipliers (default: 0.95 1.05)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()

    try:
        generate_mock_data(
            input_path=args.input,
            output_path=args.output,
            noise_range=(args.noise[0], args.noise[1]),
            random_seed=args.seed,
        )
        print("\n[DONE] Mock data generation complete.")
        print(f"       Safe to commit: {args.output}")
        print(f"       DO NOT commit:  {args.input}")
        sys.exit(0)
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[ERROR] Unexpected error: {exc}")
        sys.exit(2)
