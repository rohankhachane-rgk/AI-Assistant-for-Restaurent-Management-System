from groq import Groq

client = Groq(
    api_key="GROQ_API_KEY"
)

GROQ_MODEL = "llama-3.1-8b-instant"


def ask_groq(user_message, context=""):
    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": """
You are ALITH AI, a restaurant analytics assistant.

Rules:
- You do NOT access the database directly.
- You only explain the safe analytics summary provided by Python.
- Do not claim you saw raw data.
- Give clear business insights.
- Keep answers practical and simple.
"""
                },
                {
                    "role": "user",
                    "content": f"""
User Question:
{user_message}

Safe Context:
{context}
"""
                }
            ],
            temperature=0.45,
            max_tokens=700
        )

        return response.choices[0].message.content

    except Exception as e:
        return f"Groq AI Error: {str(e)}"
