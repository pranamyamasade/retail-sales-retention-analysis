"""Generate a deliberately messy retail e-commerce dataset (raw_sales_data.csv).

Business scenario
-----------------
An online retailer wants to know which customers come back, which channels bring
them in, and where margin leaks away. The order export feeding that analysis is
unreliable: it has gaps, repeated transactions, inconsistent text and typos.

The script works in two stages, and the order matters:
    1. Build a CLEAN, internally consistent order table with real patterns in it.
    2. Damage it in controlled, documented ways.
Because we know exactly what was broken, the cleaning module can be checked.

Usage
-----
    python data/generate_data.py
    python data/generate_data.py --rows 5000 --seed 42 --output data/raw_sales_data.csv

Requires Python 3.9+, NumPy and Pandas. All data is synthetic.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration: every assumption lives here, so it is easy to find and change
# --------------------------------------------------------------------------- #

DEFAULT_ROWS = 5_000
DEFAULT_SEED = 42
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "raw_sales_data.csv"

# Two full calendar years, so year-over-year and rolling metrics are possible.
START_DATE = pd.Timestamp("2024-01-01")
END_DATE = pd.Timestamp("2025-12-31")

# Sets the customer pool. Some customers never order, so the average buyer ends
# up with about 7 orders: enough repeat purchases to study retention.
ROWS_PER_CUSTOMER = 5.5

# Share of the final file made up of repeated transactions.
EXACT_DUPLICATE_RATE = 0.018  # byte-for-byte copies (file exported twice)
NEAR_DUPLICATE_RATE = 0.012  # same transaction, but text/date typed differently

# Typical price and unit cost per product. The gap between the two varies by
# category, which gives the later profit-margin analysis something to find.
PRODUCTS = pd.DataFrame(
    [
        ("Wireless Headphones", "Electronics", 89.0, 62.0, 0.09),
        ("Smart Watch", "Electronics", 179.0, 134.0, 0.06),
        ("Bluetooth Speaker", "Electronics", 59.0, 41.0, 0.07),
        ("Phone Case", "Electronics", 19.0, 6.0, 0.08),
        ("Running Shoes", "Apparel", 95.0, 48.0, 0.07),
        ("Denim Jacket", "Apparel", 79.0, 36.0, 0.05),
        ("Cotton T-Shirt", "Apparel", 22.0, 8.0, 0.11),
        ("Coffee Maker", "Home & Kitchen", 75.0, 47.0, 0.06),
        ("Cookware Set", "Home & Kitchen", 129.0, 84.0, 0.04),
        ("Throw Blanket", "Home & Kitchen", 35.0, 17.0, 0.07),
        ("Face Serum", "Beauty", 38.0, 11.0, 0.08),
        ("Shampoo Set", "Beauty", 27.0, 10.0, 0.08),
        ("Yoga Mat", "Sports", 32.0, 14.0, 0.08),
        ("Dumbbell Pair", "Sports", 55.0, 33.0, 0.06),
    ],
    columns=["product_name", "product_category", "list_price", "base_cost", "popularity"],
)

# Channels differ in how long their customers stay active. This is the planted
# retention signal: Paid Social buys volume, Referral and Email buy loyalty.
CHANNELS = pd.DataFrame(
    [
        ("Organic Search", 0.28, 340.0),
        ("Paid Search", 0.22, 220.0),
        ("Paid Social", 0.24, 130.0),
        ("Email", 0.12, 430.0),
        ("Referral", 0.14, 500.0),
    ],
    columns=["acquisition_channel", "share", "mean_active_days"],
)

REGIONS = np.array(["North", "South", "East", "West"], dtype=object)
REGION_SHARE = np.array([0.30, 0.22, 0.27, 0.21])

PAYMENT_METHODS = np.array(
    ["Credit Card", "Debit Card", "PayPal", "Gift Card"], dtype=object
)
PAYMENT_SHARE = np.array([0.46, 0.22, 0.25, 0.07])

DISCOUNT_LEVELS = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30])

# Spelling variants that .str.strip().str.title() alone will NOT repair. They
# force the cleaning step to use an explicit mapping table.
CATEGORY_ALIASES = {
    "Electronics": "Electronic",
    "Apparel": "Aparel",
    "Home & Kitchen": "Home and Kitchen",
    "Beauty": "Beauty Products",
    "Sports": "Sport",
}
PAYMENT_ALIASES = {
    "Credit Card": "credit_card",
    "Debit Card": "debit_card",
    "PayPal": "Pay Pal",
    "Gift Card": "giftcard",
}


# --------------------------------------------------------------------------- #
# Stage 1: build a clean, believable order table
# --------------------------------------------------------------------------- #


def build_daily_demand() -> np.ndarray:
    """Return relative demand for each day in the analysis window.

    Returns:
        One weight per calendar day. Only the ratios between days matter.
    """
    days = pd.date_range(START_DATE, END_DATE, freq="D")
    # Retail is not flat: holiday months and weekends sell more. Without this,
    # rolling averages in the EDA would show nothing but noise.
    month_weight = np.select(
        [days.month == 11, days.month == 12, days.month.isin([1, 2])],
        [1.60, 1.80, 0.80],
        default=1.0,
    )
    weekend_weight = np.where(days.day_of_week >= 5, 1.25, 1.0)
    return month_weight * weekend_weight


def build_customers(n_customers: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create customers with a channel, a region and a limited active period.

    Args:
        n_customers: Number of customers to create.
        rng: Seeded NumPy random generator.

    Returns:
        One row per customer, including the relative chance of placing an order.
    """
    n_days = (END_DATE - START_DATE).days + 1
    channel = rng.choice(len(CHANNELS), size=n_customers, p=CHANNELS["share"])

    # About one in five already shopped here before the window opens; the others
    # join over time. That mix creates cohorts of different ages.
    first_day = np.where(
        rng.random(n_customers) < 0.20, 0, rng.integers(0, n_days - 30, n_customers)
    )
    # Exponential lifetimes: many customers leave early and a few stay for
    # years, which is the usual shape of churn.
    mean_days = CHANNELS["mean_active_days"].to_numpy()[channel]
    last_day = np.minimum(
        first_day + rng.exponential(mean_days).astype(int), n_days - 1
    )

    # Gamma-distributed purchase rates make a small group of customers generate
    # a large share of orders, so value tiers (CLV) will be meaningful.
    purchase_rate = rng.gamma(shape=1.2, scale=1.0, size=n_customers)
    order_weight = purchase_rate * (last_day - first_day + 15)

    return pd.DataFrame(
        {
            "customer_id": "CUST-" + pd.Series(np.arange(1, n_customers + 1)).astype(str).str.zfill(5),
            "region": rng.choice(REGIONS, size=n_customers, p=REGION_SHARE),
            "acquisition_channel": CHANNELS["acquisition_channel"].to_numpy()[channel],
            "first_day": first_day,
            "last_day": last_day,
            "order_weight": order_weight,
        }
    )


def draw_order_days(
    first_day: np.ndarray, last_day: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Pick one order day per row, inside that customer's active period.

    Uses inverse-CDF sampling: a uniform draw between two points of the
    cumulative demand curve is mapped back to a day. It respects seasonality
    and each customer's own window without looping over customers.

    Args:
        first_day: First active day index for each order's customer.
        last_day: Last active day index for each order's customer.
        rng: Seeded NumPy random generator.

    Returns:
        Day offsets from START_DATE.
    """
    cumulative = np.concatenate([[0.0], np.cumsum(build_daily_demand())])
    draw = rng.uniform(cumulative[first_day], cumulative[last_day + 1])
    days = np.searchsorted(cumulative, draw, side="right") - 1
    return np.clip(days, first_day, last_day)


def build_clean_orders(n_orders: int, rng: np.random.Generator) -> pd.DataFrame:
    """Create the clean order table, before any data quality issue is added.

    Args:
        n_orders: Number of unique transactions.
        rng: Seeded NumPy random generator.

    Returns:
        One row per transaction, sorted by date, with true datetimes.
    """
    customers = build_customers(max(1, round(n_orders / ROWS_PER_CUSTOMER)), rng)
    weight = customers["order_weight"].to_numpy()
    buyer = customers.iloc[
        rng.choice(len(customers), size=n_orders, p=weight / weight.sum())
    ].reset_index(drop=True)

    popularity = PRODUCTS["popularity"].to_numpy()
    product = PRODUCTS.iloc[
        rng.choice(len(PRODUCTS), size=n_orders, p=popularity / popularity.sum())
    ].reset_index(drop=True)

    day = draw_order_days(
        buyer["first_day"].to_numpy(), buyer["last_day"].to_numpy(), rng
    )
    order_date = pd.Series(START_DATE + pd.to_timedelta(day, unit="D"))

    # Small price and cost movements (promotions, supplier changes) so that
    # repeated sales of one product are not identical.
    unit_price = (product["list_price"] * rng.normal(1.0, 0.05, n_orders)).round(2)
    unit_cost = (product["base_cost"] * rng.normal(1.0, 0.04, n_orders)).round(2)
    quantity = rng.choice([1, 2, 3, 4], size=n_orders, p=[0.62, 0.24, 0.10, 0.04])

    # Discounts are deeper in the holiday season, which squeezes margin exactly
    # when revenue peaks: a realistic trade-off for the EDA to uncover.
    is_holiday = order_date.dt.month.isin([11, 12]).to_numpy()
    discount_pct = np.where(
        is_holiday,
        rng.choice(DISCOUNT_LEVELS, n_orders, p=[0.25, 0.10, 0.20, 0.15, 0.20, 0.10]),
        rng.choice(DISCOUNT_LEVELS, n_orders, p=[0.58, 0.12, 0.14, 0.08, 0.06, 0.02]),
    )

    # order_value is what the customer paid for goods. Shipping stays separate
    # so that margin can be calculated with or without it.
    order_value = (quantity * unit_price * (1 - discount_pct)).round(2)
    shipping_cost = np.round(3.5 + 1.2 * quantity + rng.gamma(2.0, 1.1, n_orders), 2)

    # Apparel (sizing) and heavily discounted orders (impulse buys) are returned
    # more often, so return rate depends on something we can measure.
    return_chance = (
        0.05
        + 0.08 * (product["product_category"] == "Apparel").to_numpy()
        + 0.20 * discount_pct
    )
    status_draw = rng.random(n_orders)
    order_status = np.select(
        [status_draw < return_chance, status_draw > 0.96],
        ["Returned", "Cancelled"],
        default="Completed",
    )

    orders = pd.DataFrame(
        {
            "order_date": order_date,
            "customer_id": buyer["customer_id"],
            "region": buyer["region"],
            "acquisition_channel": buyer["acquisition_channel"],
            "product_category": product["product_category"],
            "product_name": product["product_name"],
            "quantity": quantity.astype(float),  # float, so it can hold NaN later
            "unit_price": unit_price,
            "unit_cost": unit_cost,
            "discount_pct": discount_pct,
            "shipping_cost": shipping_cost,
            "order_value": order_value,
            "payment_method": rng.choice(PAYMENT_METHODS, n_orders, p=PAYMENT_SHARE),
            "order_status": order_status,
        }
    ).sort_values("order_date", kind="stable", ignore_index=True)

    # IDs follow the date order, as they would in a real order system.
    ids = "TXN-" + pd.Series(np.arange(100_001, 100_001 + n_orders)).astype(str)
    orders.insert(0, "transaction_id", ids)
    return orders


# --------------------------------------------------------------------------- #
# Stage 2: inject realistic data quality issues
# --------------------------------------------------------------------------- #


def inject_missing_values(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Blank out values in numeric and categorical columns.

    Args:
        df: Clean orders.
        rng: Seeded NumPy random generator.

    Returns:
        A copy of the data with missing values.
    """
    out = df.copy()
    n = len(out)

    # Unrelated gaps, such as dropped fields in an export. order_value can be
    # rebuilt from quantity x price x (1 - discount), so the cleaning step
    # should recalculate it before it falls back on a median.
    out["order_value"] = out["order_value"].mask(rng.random(n) < 0.025)
    out["quantity"] = out["quantity"].mask(rng.random(n) < 0.02)
    out["discount_pct"] = out["discount_pct"].mask(rng.random(n) < 0.05)
    out["shipping_cost"] = out["shipping_cost"].mask(rng.random(n) < 0.03)
    out["order_date"] = out["order_date"].mask(rng.random(n) < 0.01)
    out["region"] = out["region"].mask(rng.random(n) < 0.03)
    out["payment_method"] = out["payment_method"].mask(rng.random(n) < 0.03)

    # Not random: one category's suppliers often omit the cost. A global median
    # would bias margins here, so cost should be imputed within each product.
    cost_gap = np.where(out["product_category"] == "Home & Kitchen", 0.14, 0.02)
    out["unit_cost"] = out["unit_cost"].mask(rng.random(n) < cost_gap)

    # Guest checkouts have no customer ID. They count towards revenue but must
    # be left out of retention, so they should be flagged and never imputed.
    out["customer_id"] = out["customer_id"].mask(rng.random(n) < 0.02)

    # Half of these gaps are the word "Unknown". isna() does not catch it.
    channel_draw = rng.random(n)
    out["acquisition_channel"] = (
        out["acquisition_channel"]
        .mask(channel_draw < 0.02)
        .mask((channel_draw >= 0.02) & (channel_draw < 0.04), "Unknown")
    )
    return out


def inject_outliers(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Add extreme numeric values that look like entry or system errors.

    Runs after the missing values, and NaN stays NaN when multiplied, so an
    outlier can never be blanked out by a later step.

    Args:
        df: Orders, possibly with missing values.
        rng: Seeded NumPy random generator.

    Returns:
        A copy of the data with outliers.
    """
    out = df.copy()
    n = len(out)

    # Misplaced decimal point: 45.90 becomes 459.00 or 4590.00.
    value_draw = rng.random(n)
    value_factor = np.select([value_draw < 0.006, value_draw < 0.018], [100.0, 10.0], 1.0)
    out["order_value"] = (out["order_value"] * value_factor).round(2)

    # A quantity typed as hundreds. order_value is left alone on purpose, so the
    # two columns disagree and the error can be proved, not just suspected.
    bulk_typo = (rng.random(n) < 0.006) & out["quantity"].notna().to_numpy()
    out["quantity"] = out["quantity"].mask(bulk_typo, rng.integers(100, 1000, n))

    # Sign errors. A price can never be negative, so this breaks a business rule
    # that an IQR check on its own could miss.
    out["unit_price"] = out["unit_price"] * np.where(rng.random(n) < 0.004, -1.0, 1.0)
    return out


def add_duplicates(df: pd.DataFrame, n_copies: int, rng: np.random.Generator) -> pd.DataFrame:
    """Append copies of randomly chosen transactions, keeping their IDs.

    Args:
        df: Source rows.
        n_copies: Number of rows to repeat.
        rng: Seeded NumPy random generator.

    Returns:
        The data with n_copies extra rows at the end.
    """
    # Choosing from IDs that are still unique keeps the two kinds of duplicate
    # separate, so the final count of repeated IDs is exact.
    unique_rows = np.flatnonzero(~df["transaction_id"].duplicated(keep=False))
    picked = rng.choice(unique_rows, size=n_copies, replace=False)
    return pd.concat([df, df.iloc[picked]], ignore_index=True)


def scramble_text(
    values: pd.Series, rng: np.random.Generator, aliases: dict[str, str] | None = None
) -> pd.Series:
    """Add inconsistent casing, stray spaces and optional spelling variants.

    Args:
        values: Clean text column. Missing values stay missing.
        rng: Seeded NumPy random generator.
        aliases: Optional map from the correct label to a wrong variant.

    Returns:
        The column with roughly 40% of its values written inconsistently.
    """
    alias = values.map(aliases) if aliases else values
    draw = rng.random(len(values))
    # One random draw selects one kind of mess per row; np.select then builds
    # the whole column in a single vectorized pass.
    messy = np.select(
        [draw < 0.10, draw < 0.20, draw < 0.28, draw < 0.35, draw < 0.40],
        [
            values.str.upper().to_numpy(dtype=object),
            values.str.lower().to_numpy(dtype=object),
            ("  " + values).to_numpy(dtype=object),
            (values + " ").to_numpy(dtype=object),
            alias.to_numpy(dtype=object),
        ],
        default=values.to_numpy(dtype=object),
    )
    return pd.Series(messy, index=values.index, name=values.name)


def scramble_dates(dates: pd.Series, rng: np.random.Generator) -> pd.Series:
    """Write dates in four formats, as if several systems were merged.

    The separator identifies the format: slashes are always DD/MM/YYYY and
    a leading two-digit number with dashes is always MM-DD-YYYY. Cleaning can
    therefore parse each format explicitly and never has to guess whether
    03/04 means March or April.

    Args:
        dates: Datetime column.
        rng: Seeded NumPy random generator.

    Returns:
        The dates as inconsistent strings. Missing dates stay missing.
    """
    draw = rng.random(len(dates))
    text = np.select(
        [draw < 0.55, draw < 0.75, draw < 0.90],
        [
            dates.dt.strftime("%Y-%m-%d").to_numpy(dtype=object),
            dates.dt.strftime("%d/%m/%Y").to_numpy(dtype=object),
            dates.dt.strftime("%m-%d-%Y").to_numpy(dtype=object),
        ],
        default=dates.dt.strftime("%b %d, %Y").to_numpy(dtype=object),
    )
    return pd.Series(text, index=dates.index, name=dates.name).mask(dates.isna())


def generate_raw_data(n_rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Build the complete messy dataset.

    Args:
        n_rows: Exact number of rows in the result, duplicates included.
        seed: Random seed. The same seed always gives the same data.

    Returns:
        The messy order table, in shuffled row order.
    """
    if n_rows < 100:
        raise ValueError("n_rows must be at least 100 so every issue can appear.")

    # A local Generator is safer than np.random.seed(): no global state, so
    # other code cannot change our results.
    rng = np.random.default_rng(seed)
    n_exact = round(n_rows * EXACT_DUPLICATE_RATE)
    n_near = round(n_rows * NEAR_DUPLICATE_RATE)

    df = build_clean_orders(n_rows - n_exact - n_near, rng)
    df = inject_missing_values(df, rng)
    df = inject_outliers(df, rng)

    # Near duplicates are added BEFORE the text is scrambled, so both copies are
    # written differently. drop_duplicates() without a subset will miss most of
    # them; they must be matched on transaction_id.
    df = add_duplicates(df, n_near, rng)
    df["order_date"] = scramble_dates(df["order_date"], rng)
    df["region"] = scramble_text(df["region"], rng)
    df["acquisition_channel"] = scramble_text(df["acquisition_channel"], rng)
    df["product_category"] = scramble_text(df["product_category"], rng, CATEGORY_ALIASES)
    df["product_name"] = scramble_text(df["product_name"], rng)
    df["payment_method"] = scramble_text(df["payment_method"], rng, PAYMENT_ALIASES)
    df["order_status"] = scramble_text(df["order_status"], rng)

    # Exact duplicates are added AFTER scrambling, so they match in every column.
    df = add_duplicates(df, n_exact, rng)

    # Shuffle, otherwise all duplicates would sit together at the end.
    return df.sample(frac=1, random_state=rng).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Reporting and command line
# --------------------------------------------------------------------------- #


def print_quality_report(df: pd.DataFrame) -> None:
    """Print the issues found in the finished data, measured from the data itself.

    Args:
        df: The messy dataset.
    """
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    price, qty, value = df["unit_price"].abs(), df["quantity"], df["order_value"]
    expected = qty * price * (1 - df["discount_pct"])

    print(f"Rows x columns:              {df.shape[0]:,} x {df.shape[1]}")
    print(f"Unique transaction IDs:      {df['transaction_id'].nunique():,}")
    print(f"Repeated transaction IDs:    {df['transaction_id'].duplicated().sum():,}")
    print(f"  of which fully identical:  {df.duplicated().sum():,}")
    print(f"Category spellings:          {df['product_category'].nunique()} (should be 5)")
    print(f"Order values 5x+ too high:   {(value > 5 * expected).sum():,}")
    print(f"Quantities of 100 or more:   {(qty >= 100).sum():,}")
    print(f"Negative unit prices:        {(df['unit_price'] < 0).sum():,}")
    print(f"\nMissing values per column:\n{missing.to_string()}")


def main() -> None:
    """Read the command line options, generate the data and save it as CSV."""
    parser = argparse.ArgumentParser(description="Generate messy retail order data.")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    df = generate_raw_data(args.rows, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    print(f"Saved {args.output}\n")
    print_quality_report(df)


if __name__ == "__main__":
    main()
