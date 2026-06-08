import json
from groq import Groq

client = Groq(
    api_key="GROQ_API_KEY"
)

MODEL = "llama-3.1-8b-instant"


def _fallback_route(prompt):
    p = prompt.lower()

    if "compare" in p:
        return {"intent": "compare_items", "items": [], "metric": "quantity", "start_year": None, "end_year": None}

    if "predict" in p or "forecast" in p or "future" in p:
        if "12" in p or "next year" in p:
            return {"intent": "predict_12_months", "target": "sales"}
        return {"intent": "predict_item", "items": [], "target_year": None}

    if "monthly" in p:
        return {"intent": "monthly_revenue"}

    if "top" in p or "most ordered" in p:
        return {"intent": "top_products"}

    if "payment" in p:
        return {"intent": "payment_analysis"}

    if "category" in p:
        return {"intent": "category_analysis"}

    if "peak" in p or "busy hour" in p:
        return {"intent": "peak_hours"}

    if "busiest day" in p:
        return {"intent": "busiest_day"}

    if "waiter" in p:
        return {"intent": "best_waiter"}

    if "chef" in p:
        return {"intent": "top_chef"}

    if "rating" in p or "feedback" in p:
        return {"intent": "feedback_analysis"}

    if "sales" in p or "revenue" in p:
        return {"intent": "sales_report"}

    return {"intent": "unknown"}


def route_question(prompt):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {
                    "role": "system",
                    "content": """
Return ONLY valid JSON. No explanation.

Classify restaurant analytics questions.

Allowed intents:
sales_report, monthly_revenue, highest_sales_month, top_products,
category_analysis, peak_hours, busiest_day, payment_analysis,
feedback_analysis, customer_type_analysis, best_waiter, top_chef,
prep_time_analysis, order_status_analysis, average_bill, dine_type_analysis,
compare_items, predict_item, predict_12_months, unknown

JSON format:
{
  "intent": "...",
  "items": [],
  "metric": "quantity/revenue/sales/orders/customers",
  "start_year": null,
  "end_year": null,
  "target_year": null,
  "target": "sales/orders/customers",
  "confidence": 0-100
}
"""
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=250
        )

        text = response.choices[0].message.content.strip()
        return json.loads(text)

    except Exception:
        return _fallback_route(prompt)
