import os
import re
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from rapidfuzz import process, fuzz

possible_files = [
    "restaurant_management_dataset_2021_2026.csv",
    "restaurant_management_dataset_200.csv",
    "restaurant_management_dataset_200(3).csv",
]

DATASET_PATH = None
for file in possible_files:
    if os.path.exists(file):
        DATASET_PATH = file
        break

if DATASET_PATH is None:
    raise FileNotFoundError("Dataset file not found. Keep CSV in same folder as main.py")

df = pd.read_csv(DATASET_PATH)
df.columns = df.columns.str.strip()

df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
df = df.dropna(subset=["order_date"])

df["year"] = df["order_date"].dt.year
df["month_number"] = df["order_date"].dt.month
df["month_name"] = df["order_date"].dt.strftime("%b")
df["year_month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()

df["hour"] = pd.to_datetime(df["order_time"], format="%H:%M:%S", errors="coerce").dt.hour

numeric_cols = [
    "quantity", "item_price", "total_item_price", "subtotal", "tax_amount",
    "discount", "final_bill", "feedback_rating", "preparation_time_mins",
    "customer_count"
]

for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)


def normalize_text(text):
    return str(text).lower().replace(" ", "").replace("-", "").strip()


def get_available_items():
    return sorted(df["item_name"].dropna().unique().tolist())


def find_items_in_prompt(prompt):
    prompt_norm = normalize_text(prompt)
    available_items = get_available_items()
    found_items = []

    for item in available_items:
        if normalize_text(item) in prompt_norm:
            found_items.append(item)

    if found_items:
        return list(dict.fromkeys(found_items))

    matches = process.extract(prompt, available_items, scorer=fuzz.partial_ratio, limit=5)

    for item, score, _ in matches:
        if score >= 78:
            found_items.append(item)

    return list(dict.fromkeys(found_items))


def extract_years(prompt):
    years = re.findall(r"\b(20\d{2})\b", prompt)
    years = [int(y) for y in years]

    if len(years) == 1:
        return years[0], years[0]

    if len(years) >= 2:
        return min(years), max(years)

    return int(df["year"].min()), int(df["year"].max())


def extract_target_year(prompt, default_year=2027):
    years = re.findall(r"\b(20\d{2})\b", prompt)
    if years:
        return int(years[-1])
    return default_year


def get_sales_by_year(year=None):
    filtered = df[df["year"] == int(year)] if year else df

    return {
        "total_sales": round(float(filtered["final_bill"].sum()), 2),
        "total_orders": int(filtered["order_id"].nunique()),
        "average_bill": round(float(filtered["final_bill"].mean()), 2),
    }


def monthly_revenue():
    return df.groupby("year_month")["final_bill"].sum().sort_index()


def monthly_revenue_by_year(year):
    filtered = df[df["year"] == int(year)]

    return (
        filtered.groupby("month_name")["final_bill"]
        .sum()
        .reindex(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        .fillna(0)
    )


def highest_sales_month():
    data = df.groupby("year_month")["final_bill"].sum()
    best_month = data.idxmax()

    return {
        "month": best_month.strftime("%b-%Y"),
        "sales": round(float(data.max()), 2)
    }


def yearly_sales():
    return df.groupby("year")["final_bill"].sum().sort_index()


def top_products(limit=10):
    return df.groupby("item_name")["quantity"].sum().sort_values(ascending=False).head(limit)


def category_analysis():
    return df.groupby("category")["final_bill"].sum().sort_values(ascending=False)


def peak_hours():
    return df.groupby("hour")["order_id"].nunique().sort_index()


def busiest_day():
    data = df["day_of_week"].value_counts()
    return {"day": data.idxmax(), "orders": int(data.max())}


def payment_analysis():
    return df["payment_method"].value_counts()


def feedback_analysis():
    return {
        "average_rating": round(float(df["feedback_rating"].mean()), 2),
        "highest_rating": float(df["feedback_rating"].max()),
        "lowest_rating": float(df["feedback_rating"].min()),
    }


def customer_type_analysis():
    return df.groupby("customer_type")["final_bill"].sum().sort_values(ascending=False)


def best_waiter():
    data = df.groupby("waiter_name")["final_bill"].sum()
    return {"waiter": data.idxmax(), "sales": round(float(data.max()), 2)}


def top_chef():
    data = df.groupby("chef_name")["final_bill"].sum()
    return {"chef": data.idxmax(), "sales": round(float(data.max()), 2)}


def prep_time_analysis():
    return {
        "average_preparation_time": round(float(df["preparation_time_mins"].mean()), 2),
        "fastest_preparation_time": float(df["preparation_time_mins"].min()),
        "slowest_preparation_time": float(df["preparation_time_mins"].max()),
    }


def order_status_analysis():
    return df["order_status"].value_counts()


def average_bill():
    return round(float(df["final_bill"].mean()), 2)


def dine_type_analysis():
    return df.groupby("dine_type")["final_bill"].sum().sort_values(ascending=False)


def compare_item_sales(items, start_year=None, end_year=None, metric="quantity"):
    if not items or len(items) < 2:
        return None

    start_year = int(start_year) if start_year else int(df["year"].min())
    end_year = int(end_year) if end_year else int(df["year"].max())

    metric_col = "final_bill" if metric in ["revenue", "sales", "amount"] else "quantity"

    filtered = df[
        (df["item_name"].isin(items)) &
        (df["year"] >= start_year) &
        (df["year"] <= end_year)
    ]

    if filtered.empty:
        return None

    return (
        filtered.groupby(["year", "item_name"])[metric_col]
        .sum()
        .unstack(fill_value=0)
        .sort_index()
    )


def compare_yearly_sales(start_year=None, end_year=None):
    start_year = int(start_year) if start_year else int(df["year"].min())
    end_year = int(end_year) if end_year else int(df["year"].max())

    filtered = df[(df["year"] >= start_year) & (df["year"] <= end_year)]
    return filtered.groupby("year")["final_bill"].sum().sort_index()


def predict_item_sales(item_name, target_year=2027):
    matched_items = find_items_in_prompt(item_name)

    if matched_items:
        item_name = matched_items[0]

    item_df = df[df["item_name"].str.lower() == item_name.lower()]

    if item_df.empty:
        return {"error": f"No data found for {item_name}"}

    yearly = item_df.groupby("year").agg(
        quantity=("quantity", "sum"),
        revenue=("final_bill", "sum"),
        orders=("order_id", "nunique"),
        avg_bill=("final_bill", "mean")
    ).reset_index()

    if len(yearly) < 2:
        return {"error": f"Not enough historical data for {item_name}"}

    yearly["trend_index"] = np.arange(len(yearly))

    X = yearly[["year", "trend_index", "orders", "avg_bill"]]

    qty_model = LinearRegression()
    revenue_model = LinearRegression()

    qty_model.fit(X, yearly["quantity"])
    revenue_model.fit(X, yearly["revenue"])

    future_X = pd.DataFrame([{
        "year": target_year,
        "trend_index": len(yearly),
        "orders": float(yearly["orders"].tail(3).mean()),
        "avg_bill": float(yearly["avg_bill"].tail(3).mean())
    }])

    predicted_quantity = max(0, qty_model.predict(future_X)[0])
    predicted_revenue = max(0, revenue_model.predict(future_X)[0])

    return {
        "item": item_name,
        "year": target_year,
        "predicted_quantity": round(float(predicted_quantity), 2),
        "predicted_revenue": round(float(predicted_revenue), 2),
    }


def predict_multiple_items(items, target_year=2027):
    return [predict_item_sales(item, target_year) for item in items]
