def understand_query(prompt):
    prompt = prompt.lower().strip()

    if "compare" in prompt:
        return {"intent": "compare_items"}

    if "predict" in prompt or "forecast" in prompt or "future" in prompt:
        if "12 month" in prompt or "next 12" in prompt or "next year" in prompt:
            return {"intent": "predict_12_months"}
        return {"intent": "predict_item"}

    if (
        "overall sales" in prompt
        or "total revenue" in prompt
        or "sales report" in prompt
        or "total sales" in prompt
        or "revenue report" in prompt
    ):
        return {"intent": "sales_report"}

    if "monthly" in prompt or "sales trend" in prompt or "revenue trend" in prompt:
        return {"intent": "monthly_revenue"}

    if "highest sales month" in prompt or "best month" in prompt or "highest revenue month" in prompt:
        return {"intent": "highest_sales_month"}

    if "top selling" in prompt or "most ordered" in prompt or "best selling food" in prompt or "top food" in prompt:
        return {"intent": "top_products"}

    if "category" in prompt:
        return {"intent": "category_analysis"}

    if "peak hour" in prompt or "busy hour" in prompt or "rush hour" in prompt or "busiest time" in prompt:
        return {"intent": "peak_hours"}

    if "busiest day" in prompt or "most crowded day" in prompt or "busy day" in prompt:
        return {"intent": "busiest_day"}

    if "payment" in prompt:
        return {"intent": "payment_analysis"}

    if "feedback" in prompt or "rating" in prompt:
        return {"intent": "feedback_analysis"}

    if "customer type" in prompt or "new vs returning" in prompt:
        return {"intent": "customer_type_analysis"}

    if "waiter" in prompt:
        return {"intent": "best_waiter"}

    if "chef" in prompt:
        return {"intent": "top_chef"}

    if "preparation" in prompt:
        return {"intent": "prep_time_analysis"}

    if "cancelled" in prompt or "order status" in prompt:
        return {"intent": "order_status_analysis"}

    if "average bill" in prompt or "average order value" in prompt:
        return {"intent": "average_bill"}

    if "dine" in prompt or "takeaway" in prompt or "delivery" in prompt:
        return {"intent": "dine_type_analysis"}

    return {"intent": "unknown"}
