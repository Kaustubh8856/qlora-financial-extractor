"""See how answers are scored, without a model."""
from schema import to_json
from scoring import score, summarize

CORRECT = {
    "company": "Acme Tools", "period": {"type": "quarter", "quarter": 1, "year": 2024}, "currency": "INR", "unit": "crore",
    "items": [{"name": "revenue", "amount": 1250.5, "change_percent": 4}, {"name": "net_profit", "amount": -30, "change_percent": None}],
}
good = to_json(CORRECT)
ANSWERS = {
    "Perfect": good,
    "Correct, but inside a code fence": f"```json\n{good}\n```",
    "Forgot that a loss is negative": good.replace("-30", "30"),
    "Number written as text": good.replace("1250.5", '"1250.5"'),
    "Invented field name": good.replace("net_profit", "net_loss"),
    "Cut off": good[:-20],
}
print(f"{'':34}valid JSON  fits schema  perfect    F1")
for name, answer in ANSWERS.items():
    result = summarize([score(answer, CORRECT) | {"seconds": 0}])
    print(f"{name:34}{'yes' if result['valid_json'] else 'no':10}  {'yes' if result['valid_schema'] else 'no':11}  {'yes' if result['perfect'] else 'no':7}  {result['f1']:4.0%}")
