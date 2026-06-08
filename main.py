import customtkinter as ctk
import re
import threading

from gemini_ai import understand_query
from groq_router import route_question
from analytics import *
from chart import show_bar_chart, show_line_chart, show_pie_chart, clear_chart
from groq_ai import ask_groq
from prediction_model_xgb import forecast_text
from safe_ai_context import make_safe_context
from dashboard_kpis import get_dashboard_kpis
from data_quality import generate_quality_report

try:
    from voice_assistant import listen, speak, stop_speaking
    VOICE_AVAILABLE = True
except Exception:
    VOICE_AVAILABLE = False


print(generate_quality_report())

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

app = ctk.CTk()
app.title("ALITH AI Restaurant Analytics Assistant")
app.geometry("1380x820")
app.minsize(1180, 740)

voice_enabled = ctk.BooleanVar(value=True)

app.grid_columnconfigure(1, weight=1)
app.grid_rowconfigure(0, weight=1)


def show_answer(text, use_voice=True):
    output_box.configure(state="normal")
    output_box.delete("1.0", "end")
    output_box.insert("end", text)
    output_box.configure(state="disabled")

    if use_voice and voice_enabled.get() and VOICE_AVAILABLE:
        stop_speaking()
        threading.Thread(target=speak, args=(text,), daemon=True).start()


def stop_voice():
    if VOICE_AVAILABLE:
        stop_speaking()


def explain_with_groq(prompt, title, result):
    safe_context = make_safe_context(title, result)
    return ask_groq(prompt, safe_context)


def get_intent_data(prompt):
    router = route_question(prompt)

    if not router or router.get("intent") == "unknown":
        fallback = understand_query(prompt)
        router["intent"] = fallback.get("intent", "unknown")

    print("Router Output:", router)
    return router


def ask_ai():
    prompt = entry.get().strip()

    if not prompt:
        show_answer("Please enter a question.", False)
        return

    try:
        router = get_intent_data(prompt)
        intent = router.get("intent", "unknown")

        if intent == "compare_items":
            items = router.get("items", [])

            if not items:
                items = find_items_in_prompt(prompt)

            start_year = router.get("start_year")
            end_year = router.get("end_year")

            if not start_year or not end_year:
                start_year, end_year = extract_years(prompt)

            metric = router.get("metric", "quantity")
            if metric == "sales":
                metric = "revenue"

            if len(items) < 2:
                clear_chart(chart_frame)
                show_answer("Please mention at least two food items to compare.", False)
                return

            data = compare_item_sales(items[:2], start_year, end_year, metric=metric)

            if data is None:
                clear_chart(chart_frame)
                show_answer("No comparison data found for these items.", False)
                return

            show_line_chart(
                chart_frame,
                data,
                f"{items[0]} vs {items[1]} Comparison",
                "Year",
                "Revenue" if metric == "revenue" else "Quantity Sold"
            )

            answer = f"""
Comparison: {items[0]} vs {items[1]}

Year Range: {start_year} to {end_year}

Metric: {"Revenue" if metric == "revenue" else "Quantity Sold"}

{data.to_string()}
"""

            groq_reply = explain_with_groq(prompt, "Item Comparison", data)
            show_answer(answer + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "predict_item":
            items = router.get("items", [])

            if not items:
                items = find_items_in_prompt(prompt)

            target_year = router.get("target_year") or extract_target_year(prompt)

            if not items:
                clear_chart(chart_frame)
                show_answer("Please mention food item name for prediction.", False)
                return

            results = predict_multiple_items(items, target_year)

            answer_lines = []
            chart_data = {}

            for result in results:
                if "error" in result:
                    answer_lines.append(result["error"])
                else:
                    answer_lines.append(
                        f"{result['item']} prediction for {result['year']}:\n"
                        f"Predicted Quantity: {result['predicted_quantity']} units\n"
                        f"Predicted Revenue: ₹{result['predicted_revenue']}"
                    )
                    chart_data[result["item"]] = result["predicted_quantity"]

            if chart_data:
                show_bar_chart(chart_frame, chart_data, f"Predicted Item Sales in {target_year}", "Item", "Predicted Quantity")
            else:
                clear_chart(chart_frame)

            answer = "\n\n".join(answer_lines)
            groq_reply = explain_with_groq(prompt, "Item Prediction", answer)
            show_answer(answer + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "predict_12_months":
            target = router.get("target", "sales")

            if target not in ["sales", "orders", "customers"]:
                if "orders" in prompt.lower():
                    target = "orders"
                elif "customers" in prompt.lower():
                    target = "customers"
                else:
                    target = "sales"

            text, forecast_df = forecast_text(target)

            show_line_chart(
                chart_frame,
                forecast_df.set_index("month")["prediction"],
                f"Next 12 Months {target.title()} Forecast",
                "Month",
                target.title()
            )

            groq_reply = explain_with_groq(prompt, f"Next 12 Months {target.title()} Forecast", text)
            show_answer(text + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "sales_report":
            year_match = re.search(r"\b(20\d{2})\b", prompt)
            year = int(year_match.group()) if year_match else None

            result = get_sales_by_year(year)

            if year:
                data = monthly_revenue_by_year(year)
                chart_title = f"Monthly Revenue in {year}"
            else:
                data = monthly_revenue()
                chart_title = "Overall Monthly Revenue"

            show_bar_chart(chart_frame, data, chart_title, "Month", "Revenue")

            answer = f"""
Total Revenue: ₹{result['total_sales']}

Total Orders: {result['total_orders']}

Average Bill: ₹{result['average_bill']}
"""

            groq_reply = explain_with_groq(prompt, "Sales Report", answer)
            show_answer(answer + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "monthly_revenue":
            year_match = re.search(r"\b(20\d{2})\b", prompt)

            if year_match:
                year = int(year_match.group())
                data = monthly_revenue_by_year(year)
                title = f"Monthly Revenue in {year}"
            else:
                data = monthly_revenue()
                title = "Monthly Revenue"

            show_line_chart(chart_frame, data, title, "Month", "Revenue")
            groq_reply = explain_with_groq(prompt, title, data)
            show_answer("Monthly revenue visualization displayed.\n\nAI Insight:\n" + groq_reply)

        elif intent == "highest_sales_month":
            clear_chart(chart_frame)
            result = highest_sales_month()
            answer = f"Highest Sales Month: {result['month']}\n\nRevenue: ₹{result['sales']}"
            groq_reply = explain_with_groq(prompt, "Highest Sales Month", answer)
            show_answer(answer + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "top_products":
            data = top_products()
            show_bar_chart(chart_frame, data, "Top Selling Items", "Items", "Quantity")
            groq_reply = explain_with_groq(prompt, "Top Selling Items", data)
            show_answer("Top selling items visualization displayed.\n\nAI Insight:\n" + groq_reply)

        elif intent == "category_analysis":
            data = category_analysis()
            show_pie_chart(chart_frame, data, "Food Category Revenue")
            groq_reply = explain_with_groq(prompt, "Food Category Revenue", data)
            show_answer("Food category revenue visualization displayed.\n\nAI Insight:\n" + groq_reply)

        elif intent == "peak_hours":
            data = peak_hours()
            show_line_chart(chart_frame, data, "Peak Restaurant Hours", "Hour", "Orders")
            groq_reply = explain_with_groq(prompt, "Peak Restaurant Hours", data)
            show_answer("Peak restaurant hours visualization displayed.\n\nAI Insight:\n" + groq_reply)

        elif intent == "busiest_day":
            clear_chart(chart_frame)
            result = busiest_day()
            answer = f"Busiest Day: {result['day']}\n\nTotal Orders: {result['orders']}"
            groq_reply = explain_with_groq(prompt, "Busiest Day", answer)
            show_answer(answer + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "payment_analysis":
            data = payment_analysis()
            show_pie_chart(chart_frame, data, "Payment Method Distribution")
            groq_reply = explain_with_groq(prompt, "Payment Method Distribution", data)
            show_answer("Payment method visualization displayed.\n\nAI Insight:\n" + groq_reply)

        elif intent == "feedback_analysis":
            clear_chart(chart_frame)
            result = feedback_analysis()
            answer = f"Average Rating: {result['average_rating']} / 5\n\nHighest Rating: {result['highest_rating']} / 5\n\nLowest Rating: {result['lowest_rating']} / 5"
            groq_reply = explain_with_groq(prompt, "Feedback Analysis", answer)
            show_answer(answer + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "customer_type_analysis":
            data = customer_type_analysis()
            show_pie_chart(chart_frame, data, "Customer Type Revenue")
            groq_reply = explain_with_groq(prompt, "Customer Type Revenue", data)
            show_answer("Customer type revenue visualization displayed.\n\nAI Insight:\n" + groq_reply)

        elif intent == "best_waiter":
            clear_chart(chart_frame)
            result = best_waiter()
            answer = f"Best Waiter: {result['waiter']}\n\nRevenue Generated: ₹{result['sales']}"
            groq_reply = explain_with_groq(prompt, "Best Waiter", answer)
            show_answer(answer + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "top_chef":
            clear_chart(chart_frame)
            result = top_chef()
            answer = f"Top Chef: {result['chef']}\n\nRevenue Generated: ₹{result['sales']}"
            groq_reply = explain_with_groq(prompt, "Top Chef", answer)
            show_answer(answer + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "prep_time_analysis":
            clear_chart(chart_frame)
            result = prep_time_analysis()
            answer = f"Average Preparation Time: {result['average_preparation_time']} minutes\n\nFastest Preparation Time: {result['fastest_preparation_time']} minutes\n\nSlowest Preparation Time: {result['slowest_preparation_time']} minutes"
            groq_reply = explain_with_groq(prompt, "Preparation Time Analysis", answer)
            show_answer(answer + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "order_status_analysis":
            data = order_status_analysis()
            show_pie_chart(chart_frame, data, "Order Status Analysis")
            groq_reply = explain_with_groq(prompt, "Order Status Analysis", data)
            show_answer("Order status visualization displayed.\n\nAI Insight:\n" + groq_reply)

        elif intent == "average_bill":
            clear_chart(chart_frame)
            result = average_bill()
            answer = f"Average Bill Amount: ₹{result}"
            groq_reply = explain_with_groq(prompt, "Average Bill", answer)
            show_answer(answer + "\n\nAI Insight:\n" + groq_reply)

        elif intent == "dine_type_analysis":
            data = dine_type_analysis()
            show_pie_chart(chart_frame, data, "Dine Type Revenue")
            groq_reply = explain_with_groq(prompt, "Dine Type Revenue", data)
            show_answer("Dine type revenue visualization displayed.\n\nAI Insight:\n" + groq_reply)

        else:
            clear_chart(chart_frame)
            show_answer(ask_groq(prompt))

    except Exception as e:
        show_answer(f"Error: {str(e)}", False)


def voice_input():
    if not VOICE_AVAILABLE:
        show_answer("Voice assistant is not available. Please install SpeechRecognition, pyttsx3, and pyaudio.", False)
        return

    stop_speaking()
    show_answer("Listening... Please speak now.", False)

    def process_voice():
        query = listen()
        if query:
            entry.delete(0, "end")
            entry.insert(0, query)
            ask_ai()
        else:
            show_answer("Sorry, I could not understand your voice.", False)

    threading.Thread(target=process_voice, daemon=True).start()


def stop_voice():
    if VOICE_AVAILABLE:
        stop_speaking()


def clear_all():
    stop_voice()
    entry.delete(0, "end")
    clear_chart(chart_frame)
    show_answer("Ask anything about restaurant analytics, prediction, comparison, or business.", False)


def set_question(question):
    stop_voice()
    entry.delete(0, "end")
    entry.insert(0, question)
    ask_ai()


def toggle_theme():
    if ctk.get_appearance_mode() == "Dark":
        ctk.set_appearance_mode("light")
    else:
        ctk.set_appearance_mode("dark")


sidebar = ctk.CTkScrollableFrame(app, width=310, corner_radius=0)
sidebar.grid(row=0, column=0, sticky="nsew")

logo = ctk.CTkLabel(sidebar, text="ALITH AI", font=ctk.CTkFont(size=30, weight="bold"))
logo.pack(pady=(30, 5))

subtitle = ctk.CTkLabel(sidebar, text="Secure Analytics + Prediction", font=ctk.CTkFont(size=14))
subtitle.pack(pady=(0, 20))

questions = [
    "Hello",
    "What is total sales?",
    "Show monthly revenue",
    "Show monthly revenue in 2025",
    "Which month had highest revenue?",
    "What are top selling items?",
    "What are peak restaurant hours?",
    "What is the busiest day?",
    "Which payment method is most used?",
    "Who is the best waiter?",
    "Who is the top chef?",
    "What is average bill?",
    "Show category analysis",
    "Show customer type analysis",
    "Show order status analysis",
    "Show dine type revenue",
    "Show feedback analysis",
    "Predict sales of Burger in 2027",
    "Predict sales of Burger and Pav Bhaji in 2027",
    "Predict next 12 months sales",
    "Predict next 12 months orders",
    "Predict next 12 months customers",
    "Compare sales between Burger and Pav Bhaji between 2021 to 2026",
    "Compare revenue of Pizza and Biryani from 2022 to 2025",
    "How can I increase restaurant sales?",
    "Suggest marketing ideas for restaurant",
    "Explain how to reduce cancelled orders"
]

for q in questions:
    btn = ctk.CTkButton(sidebar, text=q, command=lambda question=q: set_question(question), height=38, corner_radius=10, anchor="w")
    btn.pack(fill="x", padx=20, pady=5)

theme_btn = ctk.CTkButton(sidebar, text="Toggle Theme", command=toggle_theme)
theme_btn.pack(fill="x", padx=20, pady=20)

main_scroll = ctk.CTkScrollableFrame(app, corner_radius=0)
main_scroll.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
main_scroll.grid_columnconfigure(0, weight=1)

heading = ctk.CTkLabel(main_scroll, text="AI Restaurant Analytics Assistant", font=ctk.CTkFont(size=30, weight="bold"))
heading.grid(row=0, column=0, sticky="w", padx=20, pady=(25, 5))

description = ctk.CTkLabel(main_scroll, text="AI sees only safe summaries. Python handles data, prediction, and charts.", font=ctk.CTkFont(size=15))
description.grid(row=1, column=0, sticky="w", padx=20, pady=(0, 15))

kpis = get_dashboard_kpis()

kpi_frame = ctk.CTkFrame(main_scroll, corner_radius=16)
kpi_frame.grid(row=2, column=0, sticky="ew", padx=20, pady=(0, 15))
kpi_frame.grid_columnconfigure((0, 1, 2, 3, 4), weight=1)

kpi_values = [
    ("Total Revenue", f"₹{kpis['total_revenue']:,.2f}"),
    ("Total Orders", f"{kpis['total_orders']}"),
    ("Average Bill", f"₹{kpis['average_bill']:,.2f}"),
    ("Top Item", f"{kpis['top_item']}"),
    ("Best Month", f"{kpis['best_month']}"),
]

for i, (title, value) in enumerate(kpi_values):
    card = ctk.CTkFrame(kpi_frame, corner_radius=12)
    card.grid(row=0, column=i, padx=8, pady=12, sticky="nsew")

    ctk.CTkLabel(card, text=title, font=ctk.CTkFont(size=12)).pack(pady=(10, 2))
    ctk.CTkLabel(card, text=value, font=ctk.CTkFont(size=15, weight="bold")).pack(pady=(0, 10))

input_card = ctk.CTkFrame(main_scroll, corner_radius=18)
input_card.grid(row=3, column=0, sticky="ew", padx=20, pady=10)
input_card.grid_columnconfigure(0, weight=1)

entry = ctk.CTkEntry(input_card, placeholder_text="Example: compare sales between Burger and Pav Bhaji between 2021 to 2026", height=48, font=ctk.CTkFont(size=16))
entry.grid(row=0, column=0, sticky="ew", padx=20, pady=20)
entry.bind("<Return>", lambda event: ask_ai())

ask_btn = ctk.CTkButton(input_card, text="Ask AI", command=ask_ai, height=42, width=110)
ask_btn.grid(row=0, column=1, padx=(0, 10), pady=20)

voice_btn = ctk.CTkButton(input_card, text="🎤 Speak", command=voice_input, height=42, width=110, fg_color="#16a34a", hover_color="#15803d")
voice_btn.grid(row=0, column=2, padx=(0, 10), pady=20)

stop_voice_btn = ctk.CTkButton(input_card, text="⛔ Stop Voice", command=stop_voice, height=42, width=130, fg_color="#9333ea", hover_color="#7e22ce")
stop_voice_btn.grid(row=0, column=3, padx=(0, 10), pady=20)

clear_btn = ctk.CTkButton(input_card, text="Clear", command=clear_all, height=42, width=90, fg_color="#dc2626", hover_color="#b91c1c")
clear_btn.grid(row=0, column=4, padx=(0, 20), pady=20)

voice_switch = ctk.CTkSwitch(input_card, text="Voice ON/OFF", variable=voice_enabled, onvalue=True, offvalue=False)
voice_switch.grid(row=1, column=0, padx=20, pady=(0, 15), sticky="w")

output_card = ctk.CTkFrame(main_scroll, corner_radius=18, height=340)
output_card.grid(row=4, column=0, sticky="ew", padx=20, pady=10)
output_card.grid_columnconfigure(0, weight=1)
output_card.grid_propagate(False)

output_title = ctk.CTkLabel(output_card, text="AI Response", font=ctk.CTkFont(size=22, weight="bold"))
output_title.grid(row=0, column=0, sticky="w", padx=20, pady=(15, 5))

output_box = ctk.CTkTextbox(output_card, font=ctk.CTkFont(size=15), wrap="word", corner_radius=12, height=250)
output_box.grid(row=1, column=0, sticky="nsew", padx=20, pady=(0, 15))
output_box.insert("end", "Ask anything about restaurant analytics, prediction, comparison, or business.")
output_box.configure(state="disabled")

chart_card = ctk.CTkFrame(main_scroll, corner_radius=18, height=600)
chart_card.grid(row=5, column=0, sticky="ew", padx=20, pady=(10, 25))
chart_card.grid_columnconfigure(0, weight=1)
chart_card.grid_propagate(False)

chart_title = ctk.CTkLabel(chart_card, text="Data Visualization", font=ctk.CTkFont(size=22, weight="bold"))
chart_title.grid(row=0, column=0, sticky="w", padx=20, pady=(15, 5))

chart_frame = ctk.CTkFrame(chart_card, corner_radius=12, height=520)
chart_frame.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 15))
chart_frame.grid_columnconfigure(0, weight=1)
chart_frame.grid_propagate(False)

app.mainloop()
