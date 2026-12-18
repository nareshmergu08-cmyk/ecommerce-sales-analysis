# Install dependencies first:
# pip install pandas openpyxl matplotlib

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

# 1. Download public dataset
file_path = Path("Online Retail.xlsx")

if not file_path.exists():
    urlretrieve(
        "https://archive.ics.uci.edu/static/public/352/online+retail.zip",
        "online_retail.zip"
    )
    with ZipFile("online_retail.zip") as zip_file:
        zip_file.extractall(".")

df = pd.read_excel(file_path)

print("Original dataset shape:", df.shape)
print(df.head())
print(df.info())
print("\nMissing values:\n", df.isna().sum())

# 2. Clean data
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
df["Description"] = df["Description"].fillna("Unknown").str.strip()

# Exclude cancellations and nonpositive sales lines.
# Revenue represents gross positive sales, excluding returns.
df = df[
    df["InvoiceDate"].notna()
    & ~df["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    & (df["Quantity"] > 0)
    & (df["UnitPrice"] > 0)
].copy()

# 3. Feature engineering
df["Revenue"] = df["Quantity"] * df["UnitPrice"]
df["Year"] = df["InvoiceDate"].dt.year
df["Month"] = df["InvoiceDate"].dt.month
df["MonthName"] = df["InvoiceDate"].dt.month_name()
df["YearMonth"] = df["InvoiceDate"].dt.to_period("M")
df["Quarter"] = df["InvoiceDate"].dt.to_period("Q")
df["Weekday"] = df["InvoiceDate"].dt.day_name()

print("\nCleaned data:")
print(df.head())

# 4. Monthly revenue trends
monthly = df.groupby("YearMonth").agg(
    Revenue=("Revenue", "sum"),
    Orders=("InvoiceNo", "nunique"),
    Units=("Quantity", "sum")
)

monthly["Growth_%"] = monthly["Revenue"].pct_change() * 100

print("\nMonthly revenue trends:")
print(monthly.round(2))

# Monthly revenue pivot table
monthly_pivot = pd.pivot_table(
    df,
    values="Revenue",
    index="Year",
    columns="Month",
    aggfunc="sum",
    fill_value=0
)

print("\nRevenue pivot table:")
print(monthly_pivot.round(2))

# 5. Revenue trend chart
monthly["Revenue"].set_axis(
    monthly.index.astype(str)
).plot(
    kind="line",
    marker="o",
    figsize=(11, 5),
    color="teal",
    title="Monthly Revenue Trend"
)

plt.xlabel("Month")
plt.ylabel("Revenue (£)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 6. Infer product categories
# The UCI dataset has no official category column.
# These keyword groups are exploratory estimates.

category_rules = {
    "Seasonal": [
        "CHRISTMAS", "EASTER", "VALENTINE", "HALLOWEEN", "PARTY"
    ],
    "Home & Kitchen": [
        "MUG", "CUP", "PLATE", "BOWL", "KITCHEN",
        "LANTERN", "CANDLE", "FRAME", "BASKET"
    ],
    "Accessories": [
        "NECKLACE", "BRACELET", "EARRING",
        "SCARF", "BAG", "PURSE", "UMBRELLA"
    ],
    "Stationery & Gifts": [
        "CARD", "NOTEBOOK", "PAPER", "PENCIL",
        "GIFT", "RIBBON", "TOY"
    ]
}

def assign_category(description):
    description = str(description).upper()

    for category, keywords in category_rules.items():
        if any(keyword in description for keyword in keywords):
            return category

    return "Other"

# Classify unique descriptions for faster processing.
category_map = {
    description: assign_category(description)
    for description in df["Description"].unique()
}

df["Category"] = df["Description"].map(category_map)

# 7. Best categories
category_pivot = pd.pivot_table(
    df,
    values="Revenue",
    index="Category",
    aggfunc="sum"
).sort_values("Revenue", ascending=False)

category_pivot["RevenueShare_%"] = (
    category_pivot["Revenue"]
    / category_pivot["Revenue"].sum()
    * 100
)

print("\nCategory performance:")
print(category_pivot.round(2))

category_pivot["Revenue"].sort_values().plot(
    kind="barh",
    figsize=(9, 5),
    color="steelblue",
    title="Revenue by Inferred Category"
)

plt.xlabel("Revenue (£)")
plt.ylabel("Category")
plt.tight_layout()
plt.show()

# 8. Top products
top_products = df.groupby("Description").agg(
    Revenue=("Revenue", "sum"),
    Units=("Quantity", "sum")
).sort_values("Revenue", ascending=False).head(10)

print("\nTop 10 products:")
print(top_products.round(2))

# 9. Most valuable customers
# Customer value is historical revenue, not lifetime profit.
customer_data = df.dropna(subset=["CustomerID"])

customers = customer_data.groupby("CustomerID").agg(
    Revenue=("Revenue", "sum"),
    Orders=("InvoiceNo", "nunique"),
    LastPurchase=("InvoiceDate", "max")
).sort_values("Revenue", ascending=False)

customers["RevenueShare_%"] = (
    customers["Revenue"] / customers["Revenue"].sum() * 100
)

customers["CumulativeShare_%"] = customers["RevenueShare_%"].cumsum()

print("\nTop 10 customers:")
print(customers.head(10).round(2))

# 10. Pareto analysis
top_20_share = customers.head(20)["Revenue"].sum() / customers["Revenue"].sum() * 100

customers_for_80 = int(
    (customers["CumulativeShare_%"] < 80).sum() + 1
)

print(f"\nTop 20 customers generate {top_20_share:.2f}% of identified customer revenue.")
print(f"Customers needed for 80% of revenue: {customers_for_80}")
print(f"Percentage of customers: {customers_for_80 / len(customers) * 100:.2f}%")

plt.figure(figsize=(9, 5))
plt.plot(
    range(1, len(customers) + 1),
    customers["CumulativeShare_%"],
    color="purple"
)
plt.axhline(80, color="red", linestyle="--", label="80% revenue")
plt.xlabel("Customers ranked by revenue")
plt.ylabel("Cumulative revenue share (%)")
plt.title("Customer Pareto Analysis")
plt.legend()
plt.tight_layout()
plt.show()

# 11. Country performance
country_sales = df.groupby("Country")["Revenue"].sum().sort_values(
    ascending=False
)

print("\nTop 10 countries:")
print(country_sales.head(10).round(2))

# 12. Business recommendations
# Exclude December 2011 from peak-month comparison because
# the dataset ends on 9 December 2011.
complete_months = monthly[
    monthly.index < df["YearMonth"].max()
]

best_month = complete_months["Revenue"].idxmax()
best_category = category_pivot.index[0]
best_category_share = category_pivot.iloc[0]["RevenueShare_%"]
best_customer = customers.index[0]

brief = f"""# E-commerce Business Brief

## Data source

Public UCI Online Retail dataset.
https://archive.ics.uci.edu/dataset/352/online+retail

## Key findings

- Gross sales revenue £{df["Revenue"].sum():,.2f}
- Orders {df["InvoiceNo"].nunique():,}
- Best complete month {best_month}, with £{monthly.loc[best_month, "Revenue"]:,.2f}
- Largest inferred category {best_category}, with {best_category_share:.1f}% of sales
- Top customer ID {best_customer}, with £{customers.iloc[0]["Revenue"]:,.2f} in sales
- Top 20 customers account for {top_20_share:.1f}% of identified customer sales
- {customers_for_80:,} customers account for approximately 80% of identified customer sales

## Recommended actions

1. Plan inventory and campaigns ahead of {best_month}, and compare similar seasonal periods before committing spending.
2. Review stock availability for {best_category}, which contributes {best_category_share:.1f}% of sales. Validate the inferred category labels first.
3. Pilot a retention program for the top 20 customers, who contribute {top_20_share:.1f}% of identified customer sales. Measure repeat orders and margin before expanding it.

## Limitations

Sales exclude cancellations, returns and nonpositive prices.
Customer analysis excludes missing customer IDs.
Categories are inferred from descriptions.
The final month is incomplete.
Costs and profit are unavailable.
"""

print(brief)

# 13. Save results
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

monthly.to_csv(output_dir / "monthly_revenue.csv")
category_pivot.to_csv(output_dir / "category_revenue.csv")
customers.to_csv(output_dir / "customer_revenue.csv")
top_products.to_csv(output_dir / "top_products.csv")

(output_dir / "business_brief.md").write_text(
    brief,
    encoding="utf-8"
)

print("Analysis saved successfully.")