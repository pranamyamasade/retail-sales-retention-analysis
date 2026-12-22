"""Add business metrics to the cleaned retail order data.

Three groups of features, each answering a different question:
    1. Order economics: what did we really earn on this order?
    2. Purchase sequence: is the customer coming back, and how quickly?
    3. Customer value: who is worth keeping, and who has already left?

Customer-level figures are repeated on each of that customer's orders, which is
what groupby().transform() is for: it returns one value per row, so no merge is
needed. To count customers, first keep one row for each:
    df.drop_duplicates("customer_id")

Customer totals use the whole history, including orders placed after the one on
the row. That suits segmentation, but do not use them as inputs to a model that
predicts the future, because they already contain the answer.

Usage
-----
    python src/features.py
    python src/features.py --input data/clean_sales_data.csv --output data/featured_sales_data.csv

From a notebook in the notebooks/ folder:
    import sys; sys.path.append("..")
    from src.features import load_clean_data, build_features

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
DEFAULT_INPUT = DATA_DIR / "clean_sales_data.csv"
DEFAULT_OUTPUT = DATA_DIR / "featured_sales_data.csv"

REQUIRED_COLUMNS = [
    "transaction_id",
    "order_date",
    "customer_id",
    "quantity",
    "unit_cost",
    "discount_pct",
    "shipping_cost",
    "order_value",
    "order_status",
]

# Taken from this data: about 90% of repeat orders arrive within 62 days of the
# previous one, and about 95% within 92 days. A customer who has been silent for
# longer than that is unlikely to return. Recheck these for any other business.
ACTIVE_DAYS = 60
AT_RISK_DAYS = 90

# Top 20% and next 30% of customers. Tiers based on rank keep their meaning when
# prices or volumes change; fixed dollar limits would not.
HIGH_VALUE_QUANTILE = 0.80
MEDIUM_VALUE_QUANTILE = 0.50


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #


def load_clean_data(path: str | Path = DEFAULT_INPUT) -> pd.DataFrame:
    """Read the cleaned CSV, with order_date as a real datetime.

    Args:
        path: Location of the file written by src/cleaning.py.

    Returns:
        The cleaned orders.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a required column is missing.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run src/cleaning.py first, or pass --input.")
    df = pd.read_csv(path)
    absent = pd.Index(REQUIRED_COLUMNS).difference(df.columns)
    if len(absent) > 0:
        raise ValueError(f"The clean file lacks these columns: {', '.join(absent)}")
    return df.assign(order_date=pd.to_datetime(df["order_date"], format="%Y-%m-%d"))


# --------------------------------------------------------------------------- #
# 1. Order economics
# --------------------------------------------------------------------------- #


def add_order_economics(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate what each order earned after refunds, product cost and shipping.

    Assumptions, which a real project would confirm with finance:
        - Completed: we keep the payment and pay for the goods and shipping.
        - Returned: the payment is refunded and the goods go back into stock,
          so the outbound shipping cost is lost.
        - Cancelled: stopped before dispatch, so nothing is earned or lost.

    Args:
        df: Cleaned orders.

    Returns:
        A copy with net_revenue, order_profit, order_profit_margin,
        margin_band and discount_band.
    """
    out = df.copy()
    completed = out["order_status"] == "Completed"
    returned = out["order_status"] == "Returned"

    # Counting refunded orders as revenue is a common way to overstate sales.
    out["net_revenue"] = np.where(completed, out["order_value"], 0.0)

    product_cost = out["quantity"] * out["unit_cost"]
    out["order_profit"] = np.select(
        [completed, returned],
        [out["order_value"] - product_cost - out["shipping_cost"], -out["shipping_cost"]],
        default=0.0,
    ).round(2)

    # Margin has no meaning without revenue. NaN leaves those orders out of
    # averages, while 0 would drag the averages down. The inner np.where avoids
    # a division by zero, because np.where always evaluates both branches.
    earned = out["net_revenue"] > 0
    out["order_profit_margin"] = np.where(
        earned, out["order_profit"] / np.where(earned, out["net_revenue"], 1.0), np.nan
    ).round(4)

    # np.select uses the first condition that is true, so the order matters.
    margin = out["order_profit_margin"]
    out["margin_band"] = np.select(
        [margin.isna(), margin < 0, margin < 0.20, margin < 0.40],
        ["No Revenue", "Loss", "Low (under 20%)", "Healthy (20-40%)"],
        default="High (40%+)",
    )

    discount = out["discount_pct"]
    out["discount_band"] = np.select(
        [discount == 0, discount <= 0.10, discount <= 0.20],
        ["No Discount", "1-10%", "11-20%"],
        default="Over 20%",
    )
    return out


# --------------------------------------------------------------------------- #
# 2. Purchase sequence
# --------------------------------------------------------------------------- #


def add_purchase_sequence(df: pd.DataFrame) -> pd.DataFrame:
    """Place each order in its customer's purchase history.

    A purchase is any order that was not cancelled. Returned orders count: the
    customer did come back and buy, even though the revenue was refunded. Guest
    checkouts are left empty, since we cannot link them to earlier orders.

    The first order means the first one in this dataset. Customers seen in the
    opening weeks may have bought before, so read the earliest cohorts with care.

    Args:
        df: Orders with economics added.

    Returns:
        A copy sorted by date, with order_number, purchase_type,
        days_since_previous_order and cohort_month.
    """
    # Sequence features depend on row order. The ID settles same-day ties.
    out = df.sort_values(["order_date", "transaction_id"], ignore_index=True)
    is_known = out["customer_id"].notna()
    is_purchase = is_known & (out["order_status"] != "Cancelled")

    # Work on purchases only. Pandas matches results back by index, so all other
    # rows receive NaN.
    purchases = out.loc[is_purchase].groupby("customer_id")["order_date"]
    out["order_number"] = (purchases.cumcount() + 1).reindex(out.index).astype("Int64")
    out["days_since_previous_order"] = (
        purchases.diff().dt.days.reindex(out.index).astype("Int64")
    )
    out["purchase_type"] = np.select(
        [~is_known, ~is_purchase, (out["order_number"] == 1).fillna(False).to_numpy(dtype=bool)],
        ["Guest", "Cancelled", "First"],
        default="Repeat",
    )

    # Cohort = month of the first purchase: the basis of a retention table.
    # where() hides cancelled orders, so they cannot start a cohort.
    first_purchase = (
        out["order_date"].where(is_purchase).groupby(out["customer_id"]).transform("min")
    )
    out["cohort_month"] = first_purchase.dt.strftime("%Y-%m")
    return out


# --------------------------------------------------------------------------- #
# 3. Customer value
# --------------------------------------------------------------------------- #


def add_customer_value(df: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Summarize each customer's value and activity on all of their orders.

    Args:
        df: Orders with economics and purchase sequence added.
        snapshot_date: The day that counts as "today". Defaults to the last
            order date in the data. The real current date would make every
            customer in a historical file look lost.

    Returns:
        A copy with customer_orders, customer_revenue, customer_lifetime_value,
        days_since_last_order, clv_tier and customer_status.
    """
    out = df.copy()
    snapshot = out["order_date"].max() if snapshot_date is None else snapshot_date
    is_guest = out["customer_id"].isna()
    is_purchase = ~is_guest & (out["order_status"] != "Cancelled")
    customer = out.groupby("customer_id")

    # order_number is empty for cancelled orders, so count() skips them.
    out["customer_orders"] = customer["order_number"].transform("count").astype("Int64")
    out["customer_revenue"] = customer["net_revenue"].transform("sum").round(2)

    # Lifetime value is profit to date, not revenue: a customer who buys only
    # discounted goods and returns half of them can have high revenue and still
    # cost us money. It is historic value, not a forecast.
    out["customer_lifetime_value"] = customer["order_profit"].transform("sum").round(2)

    last_purchase = (
        out["order_date"].where(is_purchase).groupby(out["customer_id"]).transform("max")
    )
    out["days_since_last_order"] = (snapshot - last_purchase).dt.days.astype("Int64")

    # Use one row per customer for the cut-offs. On order rows, frequent buyers
    # would be counted many times and push the limits up.
    value_per_customer = out.loc[~is_guest].drop_duplicates("customer_id")["customer_lifetime_value"]
    medium_cut, high_cut = np.quantile(
        value_per_customer, [MEDIUM_VALUE_QUANTILE, HIGH_VALUE_QUANTILE]
    )
    value = out["customer_lifetime_value"]
    out["clv_tier"] = np.select(
        [is_guest, value >= high_cut, value >= medium_cut],
        ["Guest", "High", "Medium"],
        default="Low",
    )

    recency = out["days_since_last_order"].astype("float64")
    out["customer_status"] = np.select(
        [is_guest, recency.isna(), recency <= ACTIVE_DAYS, recency <= AT_RISK_DAYS],
        ["Guest", "No Purchase", "Active", "At Risk"],
        default="Churned",
    )
    return out


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


def validate_features(before: pd.DataFrame, after: pd.DataFrame) -> None:
    """Stop if the features changed the data or contradict each other.

    Args:
        before: Cleaned orders.
        after: Orders with features.

    Raises:
        ValueError: Naming every rule that failed.
    """
    known = after.dropna(subset=["customer_id"])
    customers = known.drop_duplicates("customer_id")
    first_orders = (known["order_number"] == 1).sum()

    failed = pd.Series(
        {
            "the number of rows changed": len(before) != len(after),
            "order_value changed": not np.isclose(before["order_value"].sum(), after["order_value"].sum()),
            "customers do not have exactly one first order": first_orders != (customers["customer_orders"] > 0).sum(),
            "customer values do not add up to order profit": not np.isclose(
                customers["customer_lifetime_value"].sum(), known["order_profit"].sum(), atol=1.0
            ),
            "a gap between orders is negative": (known["days_since_previous_order"].dropna() < 0).any(),
        }
    )
    if failed.any():
        raise ValueError("Feature checks failed: " + "; ".join(failed.index[failed]))


def build_features(clean: pd.DataFrame, snapshot_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Run all feature steps on the cleaned orders.

    Args:
        clean: Data from load_clean_data(). It is not modified.
        snapshot_date: Optional "today" for recency features.

    Returns:
        One row per order, sorted by date, with 15 new columns.
    """
    featured = (
        clean.pipe(add_order_economics)
        .pipe(add_purchase_sequence)
        .pipe(add_customer_value, snapshot_date=snapshot_date)
    )
    validate_features(clean, featured)
    return featured


def summarize_tiers(df: pd.DataFrame) -> pd.DataFrame:
    """Compare the customer value tiers, using one row per customer.

    Args:
        df: Orders with features.

    Returns:
        Customers, average orders, total value, share of value and share of
        churned customers for each tier.
    """
    customers = df.dropna(subset=["customer_id"]).drop_duplicates("customer_id")
    customers = customers.assign(is_churned=customers["customer_status"] == "Churned")
    summary = (
        customers.groupby("clv_tier")
        .agg(
            customers=("customer_id", "size"),
            avg_orders=("customer_orders", "mean"),
            total_value=("customer_lifetime_value", "sum"),
            churned_pct=("is_churned", "mean"),
        )
        .reindex(["High", "Medium", "Low"])
    )
    summary["value_share_pct"] = summary["total_value"] / summary["total_value"].sum() * 100
    summary["churned_pct"] *= 100
    return summary.astype({"avg_orders": float}).round(1)


def main() -> None:
    """Add the features, print a short summary and save the result as CSV."""
    parser = argparse.ArgumentParser(description="Add business metrics to the clean orders.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    clean = load_clean_data(args.input)
    df = build_features(clean)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    revenue, profit = df["net_revenue"].sum(), df["order_profit"].sum()
    customers = df.dropna(subset=["customer_id"]).drop_duplicates("customer_id")
    print(f"Read {args.input}")
    print(f"Rows x columns:     {len(df):,} x {df.shape[1]} ({df.shape[1] - clean.shape[1]} new)")
    print(f"Order value:        ${df['order_value'].sum():,.0f}")
    print(f"Net revenue:        ${revenue:,.0f}")
    print(f"Order profit:       ${profit:,.0f} ({profit / revenue:.1%} of net revenue)")
    print(f"\nPURCHASE TYPE (orders)\n{df['purchase_type'].value_counts().to_string()}")
    print(f"\nMARGIN BAND (orders)\n{df['margin_band'].value_counts().to_string()}")
    print(f"\nCUSTOMER STATUS (customers)\n{customers['customer_status'].value_counts().to_string()}")
    print(f"\nVALUE TIERS (customers)\n{summarize_tiers(df).to_string()}")
    print(f"\nAll checks passed. Saved {args.output}")


if __name__ == "__main__":
    main()
