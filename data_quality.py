from analytics import df


def generate_quality_report():
    missing = int(df.isnull().sum().sum())
    duplicate_orders = int(df["order_id"].duplicated().sum()) if "order_id" in df.columns else 0
    negative_bills = int((df["final_bill"] < 0).sum()) if "final_bill" in df.columns else 0
    invalid_dates = int(df["order_date"].isnull().sum()) if "order_date" in df.columns else 0

    return f"""
DATA QUALITY REPORT
Missing values: {missing}
Duplicate order IDs: {duplicate_orders}
Negative bills: {negative_bills}
Invalid dates: {invalid_dates}
Rows: {len(df)}
Columns: {len(df.columns)}
"""
