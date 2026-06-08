def make_safe_context(title, result):
    if result is None:
        result_text = "No data found."
    else:
        try:
            if hasattr(result, "to_string"):
                result_text = result.to_string()
            else:
                result_text = str(result)
        except Exception:
            result_text = str(result)

    return f"""
SAFE ANALYTICS SUMMARY

Title:
{title}

Calculated Result:
{result_text}

Security Note:
This is a processed analytics summary only.
Raw database rows are not shared with the AI model.
"""
