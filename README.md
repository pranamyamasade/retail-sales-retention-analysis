# Retail Sales and Customer Retention Analysis

An end-to-end analysis project in NumPy and Pandas. It takes a messy export of 5,000 retail orders, repairs it, adds profit and customer metrics, and answers five business questions.

> **The data is synthetic.** `data/generate_data.py` creates it, including its errors and patterns. The findings show the method and do not describe a real company.

## Business problem

An online retailer sees higher yearly sales but does not trust its order data. It wants to know whether it is really growing, where it loses margin, and which customers it is failing to keep.

## Key insights

| Question | Finding | Suggested action |
|---|---|---|
| Is revenue really growing? | **Down 7.9% in the second half** of 2025. The full year is up 3.6%, but that small gain is [sensitive to repaired data](#limitations) | Review customer acquisition and holiday demand |
| Which category earns the profit? | Apparel earns **28% of profit from 20% of revenue**; Electronics has 41% of revenue at a 19% margin | Promote Apparel and Beauty, and reduce Apparel returns (14.5%) |
| Do discounts pay? | Above 20% off, margin falls **from 33% to 1%** with no rise in units per order | Limit deep discounts and A/B test them |
| Which channels bring loyal customers? | After 180 days, **64% of Referral** customers still buy, against **9% of Paid Social** | Compare lifetime value with the cost of each channel |
| When do customers leave? | 60% buy again in the next quarter and 21% a year later | Contact the 91 high-value customers who have gone silent |

The full tables and reasoning are in [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Methodology

1. **Generate** (`data/generate_data.py`): builds a consistent order table, then adds missing values, 150 duplicate rows, mixed date formats, inconsistent labels and extreme values.
2. **Clean** (`src/cleaning.py`): standardizes text, parses each date format explicitly, and removes duplicates by transaction ID. It then repairs numbers using `order value = quantity × price × (1 - discount)`, and uses medians only when a value cannot be recovered.
3. **Cap outliers**: applies IQR fences with `np.percentile` after the repairs. Capped values go in separate columns, so genuine large orders still count towards revenue.
4. **Add features** (`src/features.py`): creates 15 metrics with `np.where`, `np.select` and `groupby().transform()`, including profit margin, lifetime value tier, days since last order and purchase cohort.
5. **Analyze** (`notebooks/analysis.ipynb`): uses `groupby`, `pivot_table`, rolling windows, a cohort retention table and three Matplotlib charts.

**How well the cleaning works:** because the data is generated, the true values are known. Errors and duplicates pushed total order value to \$789,542, which is 85% too high. Cleaning brought it to \$426,498, against a true value of \$426,489.

The code uses vectorized operations throughout, with no Python loops and no `.apply()`.

## Project structure

```
├── data/
│   └── generate_data.py      # Creates the messy raw data
├── src/
│   ├── cleaning.py           # Audit, repair, deduplication, outlier capping
│   └── features.py           # Profit, repeat purchase and customer value metrics
├── notebooks/
│   └── analysis.ipynb        # Five business questions, with charts
├── requirements.txt          # Python packages the project needs
└── README.md
```

## How to run it

Run these commands from the project folder:

```
pip install -r requirements.txt
python data/generate_data.py
python src/cleaning.py
python src/features.py
jupyter notebook notebooks/analysis.ipynb
```

The scripts save their CSV files in `data/`. The same seed always gives the same data. Tested with Python 3.13 and Pandas 2.3 and 3.0.

## Limitations

- The 3.6% growth for 2025 depends on repaired data. Leaving out the 776 orders with a repaired or estimated value turns it into a 0.5% fall. The second-half decline holds either way (7.9%, or 8.6% without those orders). Here the repaired figures match the known true values, but with real data that check would not be possible.
- Profit leaves out marketing, staff and payment fees, and assumes that returned goods go back into stock at full value.
- The history starts in January 2024, so the earliest cohorts include people who had bought before.
- "Churned" means no order for more than 90 days. About 95% of repeat orders in this data arrive within 92 days.
- The analysis shows patterns, not causes. The effect of a discount or channel change needs an experiment.
