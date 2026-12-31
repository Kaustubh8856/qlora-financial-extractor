"""The two prompts we compare, and the exact text that a Qwen3 model reads."""

# Fine-tuned models only need this. The rules are learned from the examples.
SHORT = "Extract the financial figures from the text as JSON."

# A model without fine-tuning needs every rule, and an example, in every single request.
RULES = """Extract the financial figures from the text as JSON. Reply with the JSON only, without code fences or explanations.
Rules:
- Use exactly this shape: {"company": str, "period": {"type": "quarter" or "year", "quarter": 1-4 or null, "year": int}, "currency": "INR", "USD" or "EUR", "unit": "lakh", "crore", "million" or "billion", "items": [{"name": str, "amount": number, "change_percent": number or null}]}
- Allowed item names: revenue, cost_of_sales, gross_profit, operating_expenses, operating_profit, interest, tax, net_profit.
- Turnover, sales and top line mean revenue. COGS means cost_of_sales. Opex means operating_expenses. EBIT means operating_profit. Finance costs mean interest. PAT, bottom line and net income mean net_profit.
- FY25 means the year 2025. The units cr, mn and bn mean crore, million and billion.
- Copy amounts without commas. Do not convert them to another unit.
- A loss, or an amount in brackets like (12.5), is negative. A fall in percent is negative.
- change_percent is null if the text gives no percentage for that item.
- Use the figures of the current period, never those of the previous one.
- Keep the items in the order of the text.
Example text: Acme Tools posted sales of Rs 1,250.5 crore in Q1 FY24, up 4%. It made a net loss of Rs 30 crore.
Example answer: {"company": "Acme Tools", "period": {"type": "quarter", "quarter": 1, "year": 2024}, "currency": "INR", "unit": "crore", "items": [{"name": "revenue", "amount": 1250.5, "change_percent": 4}, {"name": "net_profit", "amount": -30, "change_percent": null}]}"""

PROMPTS = {"short": SHORT, "rules": RULES}
END = "<|im_end|>"


def chat_text(system, text):
    """The prompt in Qwen3's own chat format. The empty <think> block means: answer directly.

    Training, testing and Ollama all use this one function. If the formats differed even slightly,
    the fine-tuned model would see something it was not trained on.
    """
    return (f"<|im_start|>system\n{system}{END}\n<|im_start|>user\n{text}{END}\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")
