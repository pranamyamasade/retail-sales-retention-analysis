"""Audit and clean the raw retail order data.

The order of the steps is the main design decision:
    1. Standardize text, so that equal values look equal.
    2. Parse dates with explicit formats, never by guessing.
    3. Remove duplicates by transaction_id.
    4. Repair numeric errors using the relationship between the columns.
    5. Impute only what cannot be recovered.
    6. Cap the remaining extremes with IQR fences, in separate columns.

Capping comes last on purpose. If it ran first, typing errors would distort the
fences, and genuine large orders would be cut along with the mistakes.

Usage
-----
    python src/cleaning.py
    python src/cleaning.py --input data/raw_data.csv --output data/clean_sales_data.csv

From a notebook in the notebooks/ folder:
    import sys; sys.path.append("..")
    from src.cleaning import load_raw_data, audit_data, clean_sales_data

Requires Python 3.9+, NumPy and Pandas.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_OUTPUT = DATA_DIR / "clean_sales_data.csv"

TEXT_COLUMNS = [
    "region",
    "acquisition_channel",
    "product_category",
    "product_name",
    "payment_method",
    "order_status",
]
NUMERIC_COLUMNS = [
    "quantity",
    "unit_price",
    "unit_cost",
    "discount_pct",
    "shipping_cost",
    "order_value",
]
REQUIRED_COLUMNS = ["transaction_id", "order_date", "customer_id", *TEXT_COLUMNS, *NUMERIC_COLUMNS]

# Words that mean "missing" although isna() does not see them.
MISSING_WORDS = ["", "unknown", "n/a", "na", "none", "null", "nan"]

# Variants that trimming and casing cannot fix. Keys are in title case because
# the lookup runs after the basic tidy-up.
CATEGORY_FIXES = {
    "Electronic": "Electronics",
    "Aparel": "Apparel",
    "Home And Kitchen": "Home & Kitchen",
    "Beauty Products": "Beauty",
    "Sport": "Sports",
}
PAYMENT_FIXES = {
    "Credit_Card": "Credit Card",
    "Debit_Card": "Debit Card",
    "Paypal": "PayPal",
    "Pay Pal": "PayPal",
    "Giftcard": "Gift Card",
}

# Business rule: this shop sells to consumers, and normal orders hold 1 to 4
# units. Anything above 20 is treated as a typing error.
MAX_PLAUSIBLE_QUANTITY = 20

# order_value / (quantity x unit_price) should be at most 1, or at most about 4
# when the quantity is missing. A ratio above 5 means one extra digit, and a
# ratio above 50 means two.
TEN_TIMES_RATIO = 5
HUNDRED_TIMES_RATIO = 50

IQR_MULTIPLIER = 1.5  # Tukey's standard fence


# --------------------------------------------------------------------------- #
# Load and audit
# --------------------------------------------------------------------------- #


def find_raw_file() -> Path:
    """Return the raw CSV in data/, accepting either project file name.

    Raises:
        FileNotFoundError: If neither file exists.
    """
    short_name, long_name = DATA_DIR / "raw_data.csv", DATA_DIR / "raw_sales_data.csv"
    if short_name.exists():
        return short_name
    if long_name.exists():
        return long_name
    raise FileNotFoundError(
        f"No raw_data.csv or raw_sales_data.csv in {DATA_DIR}. "
        "Run data/generate_data.py first, or pass --input."
    )


def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """Read the raw CSV and check that the expected columns are present.

    Args:
        path: CSV location. If omitted, the file is looked up in data/.

    Returns:
        The raw data, unchanged.

    Raises:
        ValueError: If a required column is missing.
    """
    df = pd.read_csv(find_raw_file() if path is None else path)
    # Fail early with a clear message, not later with a confusing KeyError.
    absent = pd.Index(REQUIRED_COLUMNS).difference(df.columns)
    if len(absent) > 0:
        raise ValueError(f"The raw file lacks these columns: {', '.join(absent)}")
    return df


def audit_data(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize data quality for each column, without changing anything.

    Args:
        df: Raw or cleaned order data.

    Returns:
        One row per column: type, missing count and share, disguised missing
        values, untrimmed values, and unique values before and after ignoring
        case and spaces. A gap between the last two reveals messy labels.
    """
    # melt() stacks the text columns into one, so a single vectorized string
    # operation covers all of them.
    text = df[TEXT_COLUMNS].melt(var_name="column", value_name="value").dropna()
    trimmed = text["value"].str.strip()
    text = text.assign(
        disguised_missing=trimmed.str.lower().isin(MISSING_WORDS),
        untrimmed=text["value"] != trimmed,
        folded=trimmed.str.lower(),
    )
    by_column = text.groupby("column")

    audit = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "disguised_missing": by_column["disguised_missing"].sum(),
            "untrimmed": by_column["untrimmed"].sum(),
            "unique": df.nunique(),
            "unique_ignoring_case": by_column["folded"].nunique(),
        }
    ).reindex(df.columns)
    counts = ["disguised_missing", "untrimmed"]
    audit[counts] = audit[counts].fillna(0).astype(int)
    audit["unique_ignoring_case"] = (
        audit["unique_ignoring_case"].fillna(audit["unique"]).astype(int)
    )
    return audit


# --------------------------------------------------------------------------- #
# Text, dates and duplicates
# --------------------------------------------------------------------------- #


def standardize_text(values: pd.Series, fixes: dict[str, str] | None = None) -> pd.Series:
    """Give each label one spelling and turn disguised gaps into real ones.

    Args:
        values: Text column.
        fixes: Optional map from a title-case variant to the correct label.

    Returns:
        The tidy column. Labels that are not in the map are kept, so a new
        category shows up in the results and is not lost silently.
    """
    tidy = values.str.strip().str.replace(r"\s+", " ", regex=True).str.title()
    tidy = tidy.mask(tidy.str.lower().isin(MISSING_WORDS))
    return tidy.replace(fixes) if fixes else tidy


def parse_mixed_dates(values: pd.Series) -> pd.Series:
    """Parse the four known date formats explicitly.

    pd.to_datetime without a format would have to guess whether 03/04/2024 is
    March or April. Here the separator identifies the format, so each pass
    accepts exactly one layout and everything else stays empty.

    Args:
        values: Date strings.

    Returns:
        Datetimes. Text in any other format becomes NaT and is reported.
    """
    text = values.str.strip()
    iso = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    day_first = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    month_first = pd.to_datetime(text, format="%m-%d-%Y", errors="coerce")
    written = pd.to_datetime(text, format="%b %d, %Y", errors="coerce")
    return iso.fillna(day_first).fillna(month_first).fillna(written)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per transaction_id, choosing the most complete copy.

    drop_duplicates() on all columns would miss copies whose text was typed
    differently, and each one missed would count its revenue twice.

    Args:
        df: Orders with standardized text.

    Returns:
        Orders with unique IDs, sorted by transaction_id.
    """
    return (
        df.assign(_filled=df.notna().sum(axis=1))
        .sort_values(["transaction_id", "_filled"], ascending=[True, False], kind="stable")
        .drop_duplicates(subset="transaction_id", keep="first")
        .drop(columns="_filled")
        .reset_index(drop=True)
    )


def fill_dates_from_id_order(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate missing dates from the neighbouring transaction IDs.

    IDs are issued in sequence, so an order between two orders of 5 March was
    also placed on 5 March. The rule is tested on the known dates first, and if
    they do not rise with the ID, nothing is filled.

    Args:
        df: Orders sorted by transaction_id, with parsed dates.

    Returns:
        A copy with dates filled and a date_estimated flag.
    """
    out = df.copy()
    missing = out["order_date"].isna()
    if out["order_date"].dropna().is_monotonic_increasing:
        out["order_date"] = out["order_date"].ffill().bfill()
    out["date_estimated"] = missing & out["order_date"].notna()
    return out


# --------------------------------------------------------------------------- #
# Numeric repair and imputation
# --------------------------------------------------------------------------- #


def repair_numeric_errors(df: pd.DataFrame) -> pd.DataFrame:
    """Correct numeric values using order_value = quantity x price x (1 - discount).

    With one value wrong or missing, the others reveal it. That gives the real
    figure, while a median would only give a typical one.

    Args:
        df: Deduplicated orders.

    Returns:
        A copy with repaired values and the flags quantity_repaired,
        discount_repaired and value_repaired.
    """
    out = df.copy()

    # A price cannot be negative, and the size of the number is still right.
    price = out["unit_price"].abs()

    # The mistyped quantity holds no usable information, so treat it as missing
    # and work it out again below.
    quantity = out["quantity"].where(out["quantity"].between(1, MAX_PLAUSIBLE_QUANTITY))

    # Undo misplaced decimal points. This must come before quantity and
    # discount are derived from order_value, or the error would spread.
    ratio = out["order_value"] / (price * quantity.fillna(1))
    divisor = np.select(
        [ratio > HUNDRED_TIMES_RATIO, ratio > TEN_TIMES_RATIO], [100.0, 10.0], default=1.0
    )
    value = (out["order_value"] / divisor).round(2)

    # Recover quantity. With a known discount the division is exact. Without
    # one, rounding up gives the smallest whole quantity that does not imply
    # the customer paid more than the list price.
    units_paid = value / price
    derived_quantity = np.where(
        out["discount_pct"].notna(),
        (units_paid / (1 - out["discount_pct"])).round(),
        np.ceil(units_paid - 0.005),
    )
    quantity = quantity.fillna(pd.Series(derived_quantity, index=out.index))
    # If order_value is missing too, nothing is left to derive it from.
    quantity = quantity.fillna(quantity.median()).clip(lower=1).round()

    # Recover discount in the same way. When order_value is missing as well,
    # assume 0, the most common case, so that no discount is invented.
    derived_discount = (1 - value / (quantity * price)).round(2).clip(0, 1)
    discount = out["discount_pct"].fillna(derived_discount).fillna(0.0)

    value = value.fillna((quantity * price * (1 - discount)).round(2))

    # Flags let an analyst test whether a finding depends on repaired rows.
    out["quantity_repaired"] = out["quantity"].ne(quantity)
    out["discount_repaired"] = out["discount_pct"].isna()
    out["value_repaired"] = out["order_value"].isna() | (divisor > 1)

    out["unit_price"] = price
    out["quantity"] = quantity.astype(int)
    out["discount_pct"] = discount
    out["order_value"] = value
    return out


def impute_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill the remaining gaps with the most specific evidence available.

    Args:
        df: Orders after numeric repair.

    Returns:
        A copy in which only customer_id may still be missing.
    """
    out = df.copy()

    # Cost is missing mostly in Home & Kitchen. A global median would mix phone
    # cases with cookware and distort margin, so use the same product's median.
    out["cost_imputed"] = out["unit_cost"].isna()
    out["unit_cost"] = out["unit_cost"].fillna(
        out.groupby("product_name")["unit_cost"].transform("median").round(2)
    )

    # Shipping depends on the number of units, so compare like with like. The
    # overall median covers a quantity for which no shipping cost is known.
    out["shipping_cost"] = (
        out["shipping_cost"]
        .fillna(out.groupby("quantity")["shipping_cost"].transform("median").round(2))
        .fillna(out["shipping_cost"].median())
    )

    # Region and channel belong to the customer, so another order from the same
    # customer gives the true value. transform() returns NaN for guests.
    customer = out.groupby("customer_id")
    out["region"] = out["region"].fillna(customer["region"].transform("first"))
    out["acquisition_channel"] = out["acquisition_channel"].fillna(
        customer["acquisition_channel"].transform("first")
    )

    # "Unknown" is honest. Filling in the most common label would inflate it.
    labels = ["region", "acquisition_channel", "payment_method"]
    out[labels] = out[labels].fillna("Unknown")

    # A missing customer_id is a guest checkout. An invented ID would create a
    # false customer and corrupt every retention figure, so only flag it.
    out["is_guest"] = out["customer_id"].isna()
    return out


# --------------------------------------------------------------------------- #
# Outlier capping
# --------------------------------------------------------------------------- #


def iqr_fences(values: pd.Series, multiplier: float = IQR_MULTIPLIER) -> tuple[float, float]:
    """Calculate the lower and upper IQR fence with NumPy.

    Args:
        values: Numeric column. Missing values are ignored.
        multiplier: Number of IQRs allowed beyond the quartiles.

    Returns:
        The lower and upper fence.
    """
    q1, q3 = np.percentile(values.dropna().to_numpy(), [25, 75])
    spread = q3 - q1
    return float(q1 - multiplier * spread), float(q3 + multiplier * spread)


def cap_outliers(values: pd.Series, multiplier: float = IQR_MULTIPLIER) -> pd.Series:
    """Limit extreme values to the IQR fences.

    Capping keeps the row. Dropping it would also lose a real order.

    Args:
        values: Numeric column.
        multiplier: Number of IQRs allowed beyond the quartiles.

    Returns:
        The capped column, rounded to cents.
    """
    lower, upper = iqr_fences(values, multiplier)
    capped = np.clip(values.to_numpy(dtype=float), lower, upper).round(2)
    return pd.Series(capped, index=values.index, name=values.name)


def add_capped_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add capped versions next to the true amounts.

    By now the errors are repaired, so what lies above the fence is a genuine
    large order. Use order_value for totals such as revenue and margin, and
    order_value_capped for averages that a few big orders would pull upwards.

    Args:
        df: Repaired and imputed orders.

    Returns:
        A copy with order_value_capped and shipping_cost_capped.
    """
    return df.assign(
        order_value_capped=cap_outliers(df["order_value"]),
        shipping_cost_capped=cap_outliers(df["shipping_cost"]),
    )


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def validate_clean_data(df: pd.DataFrame) -> None:
    """Stop the pipeline if the result breaks a rule later modules rely on.

    Args:
        df: Cleaned orders.

    Raises:
        ValueError: Naming every rule that failed.
    """
    # Compare amounts to the cent, plus a small allowance for the rounded discount.
    expected = df["quantity"] * df["unit_price"] * (1 - df["discount_pct"])
    tolerance = 0.02 + 0.006 * df["quantity"] * df["unit_price"]
    optional = ["customer_id", "order_date"]

    failed = pd.Series(
        {
            "transaction_id is not unique": df["transaction_id"].duplicated().any(),
            "missing values remain": df.drop(columns=optional).isna().any(axis=None),
            "a price or cost is not positive": (df[["unit_price", "unit_cost"]] <= 0).any(axis=None),
            "a quantity is implausible": (~df["quantity"].between(1, MAX_PLAUSIBLE_QUANTITY)).any(),
            "a discount is outside 0 to 1": (~df["discount_pct"].between(0, 1)).any(),
            "order_value does not match its parts": ((df["order_value"] - expected).abs() > tolerance).any(),
        }
    )
    if failed.any():
        raise ValueError("Cleaning checks failed: " + "; ".join(failed.index[failed]))


def clean_sales_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline.

    Args:
        raw: Data from load_raw_data(). It is not modified.

    Returns:
        One validated row per transaction, in ID order.
    """
    df = raw.assign(
        order_date=parse_mixed_dates(raw["order_date"]),
        region=standardize_text(raw["region"]),
        acquisition_channel=standardize_text(raw["acquisition_channel"]),
        product_category=standardize_text(raw["product_category"], CATEGORY_FIXES),
        product_name=standardize_text(raw["product_name"]),
        payment_method=standardize_text(raw["payment_method"], PAYMENT_FIXES),
        order_status=standardize_text(raw["order_status"]),
    )
    df = (
        df.pipe(remove_duplicates)
        .pipe(fill_dates_from_id_order)
        .pipe(repair_numeric_errors)
        .pipe(impute_missing_values)
        .pipe(add_capped_columns)
    )
    validate_clean_data(df)
    return df


def summarize_cleaning(raw: pd.DataFrame, clean: pd.DataFrame) -> pd.Series:
    """Count what the pipeline changed, for the README and for reviewers.

    Args:
        raw: Data before cleaning.
        clean: Data after cleaning.

    Returns:
        One count per type of change.
    """
    unreadable = raw["order_date"].notna() & parse_mixed_dates(raw["order_date"]).isna()
    return pd.Series(
        {
            "Rows before": len(raw),
            "Duplicate rows removed": len(raw) - len(clean),
            "Rows after": len(clean),
            "Dates in an unknown format": unreadable.sum(),
            "Dates estimated from ID order": clean["date_estimated"].sum(),
            "Dates still missing": clean["order_date"].isna().sum(),
            "Quantities repaired": clean["quantity_repaired"].sum(),
            "Discounts repaired": clean["discount_repaired"].sum(),
            "Order values repaired": clean["value_repaired"].sum(),
            "Unit costs imputed": clean["cost_imputed"].sum(),
            "Guest checkouts flagged": clean["is_guest"].sum(),
            "Order values above the IQR fence": (clean["order_value"] > clean["order_value_capped"]).sum(),
        }
    ).astype(int)


def main() -> None:
    """Audit the raw file, clean it, and save the result as CSV."""
    parser = argparse.ArgumentParser(description="Audit and clean the raw order data.")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    source = args.input or find_raw_file()
    raw = load_raw_data(source)
    print(f"Read {source}\n\nAUDIT OF THE RAW DATA\n{audit_data(raw).to_string()}\n")

    clean = clean_sales_data(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(args.output, index=False)
    print(f"WHAT CLEANING CHANGED\n{summarize_cleaning(raw, clean).to_string()}")
    print(f"\nAll checks passed. Saved {args.output}")


if __name__ == "__main__":
    main()
