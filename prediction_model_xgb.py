import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

from analytics import df


def _monthly_training_data():
    data = df.copy()
    data["year_month"] = data["order_date"].dt.to_period("M").dt.to_timestamp()

    monthly = data.groupby("year_month").agg(
        sales=("final_bill", "sum"),
        orders=("order_id", "nunique"),
        customers=("customer_count", "sum"),
        avg_bill=("final_bill", "mean"),
        quantity=("quantity", "sum"),
        discount=("discount", "sum"),
        rating=("feedback_rating", "mean"),
    ).reset_index()

    monthly["year"] = monthly["year_month"].dt.year
    monthly["month"] = monthly["year_month"].dt.month
    monthly["quarter"] = monthly["year_month"].dt.quarter
    monthly["month_index"] = np.arange(len(monthly))

    monthly["sin_month"] = np.sin(2 * np.pi * monthly["month"] / 12)
    monthly["cos_month"] = np.cos(2 * np.pi * monthly["month"] / 12)

    for col in ["sales", "orders", "customers"]:
        monthly[f"{col}_lag_1"] = monthly[col].shift(1)
        monthly[f"{col}_lag_2"] = monthly[col].shift(2)
        monthly[f"{col}_lag_3"] = monthly[col].shift(3)
        monthly[f"{col}_rolling_3"] = monthly[col].rolling(3).mean()
        monthly[f"{col}_rolling_6"] = monthly[col].rolling(6).mean()

    monthly = monthly.bfill().fillna(0)
    return monthly


def _feature_columns():
    return [
        "year", "month", "quarter", "month_index",
        "sin_month", "cos_month", "avg_bill", "quantity", "discount", "rating",
        "sales_lag_1", "sales_lag_2", "sales_lag_3", "sales_rolling_3", "sales_rolling_6",
        "orders_lag_1", "orders_lag_2", "orders_lag_3", "orders_rolling_3", "orders_rolling_6",
        "customers_lag_1", "customers_lag_2", "customers_lag_3", "customers_rolling_3", "customers_rolling_6",
    ]


def _select_model(X, y):
    models = {
        "RandomForest": RandomForestRegressor(n_estimators=500, max_depth=10, min_samples_leaf=2, random_state=42),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=500, max_depth=10, min_samples_leaf=2, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=350, learning_rate=0.04, max_depth=3, random_state=42),
        "Ridge": Ridge(alpha=1.0),
        "LinearRegression": LinearRegression(),
    }

    if XGBOOST_AVAILABLE:
        models["XGBoost"] = XGBRegressor(
            n_estimators=400,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            objective="reg:squarederror"
        )

    split = max(6, int(len(X) * 0.8))
    split = min(split, len(X) - 1)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]
    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    best_name = None
    best_model = None
    best_mae = float("inf")
    best_r2 = 0

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        r2 = r2_score(y_test, pred) if len(y_test) > 1 else 0

        if mae < best_mae:
            best_name = name
            best_model = model
            best_mae = mae
            best_r2 = r2

    best_model.fit(X, y)
    return best_name, best_model, best_mae, best_r2


def forecast_next_12_months(target="sales"):
    monthly = _monthly_training_data()

    if target not in ["sales", "orders", "customers"]:
        target = "sales"

    features = _feature_columns()
    X = monthly[features]
    y = monthly[target]

    model_name, model, mae, r2 = _select_model(X, y)

    last_date = monthly["year_month"].max()
    last_month_index = int(monthly["month_index"].max())

    history = monthly.copy()
    rows = []

    avg_bill = float(monthly["avg_bill"].tail(6).mean())
    quantity = float(monthly["quantity"].tail(6).mean())
    discount = float(monthly["discount"].tail(6).mean())
    rating = float(monthly["rating"].tail(6).mean())

    for i in range(1, 13):
        future_date = last_date + pd.DateOffset(months=i)

        row = {
            "year": future_date.year,
            "month": future_date.month,
            "quarter": future_date.quarter,
            "month_index": last_month_index + i,
            "sin_month": np.sin(2 * np.pi * future_date.month / 12),
            "cos_month": np.cos(2 * np.pi * future_date.month / 12),
            "avg_bill": avg_bill,
            "quantity": quantity,
            "discount": discount,
            "rating": rating,
        }

        for col in ["sales", "orders", "customers"]:
            values = history[col].tolist()
            row[f"{col}_lag_1"] = values[-1]
            row[f"{col}_lag_2"] = values[-2] if len(values) >= 2 else values[-1]
            row[f"{col}_lag_3"] = values[-3] if len(values) >= 3 else values[-1]
            row[f"{col}_rolling_3"] = np.mean(values[-3:])
            row[f"{col}_rolling_6"] = np.mean(values[-6:])

        pred = max(0, float(model.predict(pd.DataFrame([row])[features])[0]))

        rows.append({"month": future_date.strftime("%Y-%m"), "prediction": round(pred, 2)})

        new_row = {
            "year_month": future_date,
            "sales": pred if target == "sales" else float(history["sales"].tail(3).mean()),
            "orders": pred if target == "orders" else float(history["orders"].tail(3).mean()),
            "customers": pred if target == "customers" else float(history["customers"].tail(3).mean()),
            "avg_bill": avg_bill,
            "quantity": quantity,
            "discount": discount,
            "rating": rating,
            "year": future_date.year,
            "month": future_date.month,
            "quarter": future_date.quarter,
            "month_index": last_month_index + i,
        }

        history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)

    forecast = pd.DataFrame(rows)

    return {
        "target": target,
        "model": model_name,
        "mae": round(float(mae), 2),
        "r2": round(float(r2), 3),
        "total_prediction": round(float(forecast["prediction"].sum()), 2),
        "forecast": forecast
    }


def forecast_text(target="sales"):
    result = forecast_next_12_months(target)

    lines = [
        f"Next 12 Months {target.title()} Forecast",
        f"Model Used: {result['model']}",
        f"Validation MAE: {result['mae']}",
        f"R² Score: {result['r2']}",
        f"Total Predicted {target.title()}: {'₹' if target == 'sales' else ''}{result['total_prediction']:,.2f}",
        "",
        "Month-wise prediction:"
    ]

    for _, row in result["forecast"].iterrows():
        if target == "sales":
            lines.append(f"{row['month']}: ₹{row['prediction']:,.2f}")
        else:
            lines.append(f"{row['month']}: {round(row['prediction'])}")

    return "\n".join(lines), result["forecast"]
