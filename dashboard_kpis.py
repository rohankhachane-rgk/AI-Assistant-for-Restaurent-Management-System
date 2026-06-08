from analytics import df


def get_dashboard_kpis():
    total_revenue = round(float(df["final_bill"].sum()), 2)
    total_orders = int(df["order_id"].nunique())
    average_bill = round(float(df["final_bill"].mean()), 2)

    top_item_series = df.groupby("item_name")["quantity"].sum().sort_values(ascending=False)
    top_item = top_item_series.index[0] if not top_item_series.empty else "N/A"

    monthly = df.groupby("year_month")["final_bill"].sum()
    best_month = monthly.idxmax().strftime("%b-%Y") if not monthly.empty else "N/A"

    return {
        "total_revenue": total_revenue,
        "total_orders": total_orders,
        "average_bill": average_bill,
        "top_item": top_item,
        "best_month": best_month,
    }
