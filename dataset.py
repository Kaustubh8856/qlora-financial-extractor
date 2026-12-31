"""Make fake financial texts together with their correct JSON.

We choose the figures first and then write a text around them. So the correct answer is always known,
and nobody has to label 1,000 texts by hand.
"""
import json

from schema import to_json
from settings import DATA

# The test companies never appear in training. Otherwise the model could simply remember them.
TRAIN_COMPANIES = [a + " " + b for a in ["Zenith", "Bluewater", "Kaveri", "Northgate", "Orchid", "Sahyadri", "Falcon", "Maple", "Silverline", "Indus", "Granite", "Lotus"]
                   for b in ["Foods", "Motors", "Textiles", "Pharma", "Logistics", "Energy", "Software", "Cement"]]
TEST_COMPANIES = [a + " " + b for a in ["Harbour", "Nilgiri", "Copperfield", "Aurora", "Vindhya", "Redwood"]
                  for b in ["Chemicals", "Airways", "Paints", "Retail", "Steel", "Media"]]

WORDS = {
    "revenue": ["revenue", "sales", "turnover", "top line"],
    "cost_of_sales": ["cost of sales", "COGS", "cost of goods sold"],
    "gross_profit": ["gross profit"],
    "operating_expenses": ["operating expenses", "opex"],
    "operating_profit": ["operating profit", "EBIT"],
    "interest": ["interest", "finance costs"],
    "tax": ["tax", "tax expense"],
    "net_profit": ["net profit", "PAT", "net income", "bottom line"],
}
CAN_BE_NEGATIVE = {"operating_profit", "net_profit"}
MONEY = {"INR": (["Rs ", "Rs. ", "INR ", "₹"], ["crore", "crore", "lakh"]),
         "USD": (["$", "US$", "USD "], ["million", "million", "billion"]),
         "EUR": (["€", "EUR "], ["million", "billion"])}
SHORT_UNITS = {"crore": "cr", "lakh": "lakh", "million": "mn", "billion": "bn"}


def make_report(rng, companies):
    """Choose the figures."""
    currency = rng.choice(["INR", "INR", "USD", "EUR"])
    unit = rng.choice(MONEY[currency][1])
    top = {"billion": 90, "million": 4000, "crore": 9000, "lakh": 9000}[unit]
    chosen = rng.sample(list(WORDS), rng.randint(2, 5))
    names = [name for name in WORDS if name in chosen]
    items = []
    for name in names:
        amount = round(rng.uniform(top / 100, top), rng.choice([0, 1, 2]))
        if name in CAN_BE_NEGATIVE and rng.random() < 0.3:
            amount = -amount
        # A percentage next to a loss is ambiguous (did the loss grow?), so losses get none.
        change = round(rng.uniform(-40, 60), rng.choice([0, 1])) if amount > 0 and rng.random() < 0.55 else None
        items.append({"name": name, "amount": tidy(amount), "change_percent": tidy(change) or None})
    quarter = rng.choice([1, 2, 3, 4, None])
    period = {"type": "quarter" if quarter else "year", "quarter": quarter, "year": rng.randint(2019, 2026)}
    return {"company": rng.choice(companies), "period": period, "currency": currency, "unit": unit, "items": items}


def tidy(number):
    """12.0 -> 12, so that the JSON looks like the text."""
    return int(number) if number is not None and number == int(number) else number


class Writer:
    """Small pieces of text that the styles below are built from. One choice of words per text."""

    def __init__(self, rng, report):
        self.rng, self.report = rng, report
        self.sign = rng.choice(MONEY[report["currency"]][0])
        self.company = report["company"]
        self.items = [(item, rng.choice(WORDS[item["name"]])) for item in report["items"]]

    def period(self):
        quarter, year = self.report["period"]["quarter"], self.report["period"]["year"]
        if quarter:
            word = ["first", "second", "third", "fourth"][quarter - 1]
            return self.rng.choice([f"Q{quarter} FY{year % 100}", f"Q{quarter} {year}", f"the {word} quarter of {year}"])
        return self.rng.choice([f"FY{year % 100}", f"FY{year}", f"the year {year}"])

    def money(self, amount, short=False):
        unit = self.report["unit"]
        return f"{self.sign}{abs(amount):,} {SHORT_UNITS[unit] if short else unit}"

    def bracket(self, amount):
        return f"({abs(amount):,})" if amount < 0 else f"{amount:,}"

    def loss_word(self, item, word):
        """'net profit' -> 'net loss' when the amount is negative."""
        if item["amount"] >= 0:
            return word
        return "net loss" if item["name"] == "net_profit" else "operating loss"

    def change(self, item, up="up", down="down"):
        percent = item["change_percent"]
        return "" if percent is None else f"{up if percent > 0 else down} {abs(percent)}%"

    def previous(self, item):
        """The figure of the year before. It is there to mislead the model."""
        percent = item["change_percent"]
        growth = self.rng.uniform(1.05, 1.6) if percent is None else 1 + percent / 100
        return round(abs(item["amount"]) / growth, 1)


def press_release(w):
    parts = []
    for item, word in w.items:
        change = w.change(item, "an increase of", "a decrease of")
        parts.append(f"{w.loss_word(item, word)} of {w.money(item['amount'])}" + (f", {change} over the previous year" if change else ""))
    return f"{w.company} today announced its results for {w.period()}. The company reported " + "; ".join(parts) + "."


def table(w):
    year = w.report["period"]["year"]
    lines = [w.company, f"Results for {w.period()} ({w.sign.strip()} in {w.report['unit']})", f"Particulars | {year} | {year - 1} | Change"]
    for item, word in w.items:
        percent = item["change_percent"]
        lines.append(f"{word.capitalize() if word.islower() else word} | {w.bracket(item['amount'])} | {w.previous(item):,} | {'-' if percent is None else f'{percent}%'}")
    return "\n".join(lines)


def bullets(w):
    lines = [f"{w.company} - {w.period()} highlights"]
    for item, word in w.items:
        change = w.change(item)
        lines.append(f"- {w.loss_word(item, word).capitalize() if word.islower() else w.loss_word(item, word)}: {w.money(item['amount'])}" + (f" ({change})" if change else ""))
    return "\n".join(lines)


def chat_note(w):
    parts = []
    for item, word in w.items:
        change = w.change(item)
        parts.append(f"{w.loss_word(item, word)} {w.money(item['amount'], short=True)}" + (f" {change}" if change else ""))
    return f"{w.company} {w.period()} numbers are out, " + ", ".join(parts)


def news(w):
    sentences = []
    for item, word in w.items:
        verb = w.rng.choice(["stood at", "came in at"])
        change = w.change(item)
        previous = f" compared with {w.money(w.previous(item))} a year earlier" if w.rng.random() < 0.4 else ""
        sentences.append(f"{w.loss_word(item, word)} {verb} {w.money(item['amount'])}" + (f", {change}" if change else "") + previous)
    text = f"In {w.period()}, {w.company} saw mixed trading. " + ". ".join(s[0].upper() + s[1:] for s in sentences) + "."
    return text


# The next two styles are only used in the test set.
def email(w):
    lines = ["Hi team,", f"please find the figures of {w.company} for {w.period()} below. All amounts in {w.report['currency']} {w.report['unit']}."]
    for item, word in w.items:
        change = w.change(item, "+", "-").replace(" ", "")
        lines.append(f"{word} = {w.bracket(item['amount'])}" + (f" [{change}]" if change else ""))
    return "\n".join(lines + ["Last year's numbers will follow tomorrow.", "Thanks"])


def analyst(w):
    parts = []
    for item, word in w.items:
        change = w.change(item, "growing", "shrinking")
        verb = "lost" if item["amount"] < 0 else "booked"
        parts.append(f"{verb} {w.money(item['amount'])} at the {word} level" + (f", {change}" if change else ""))
    return f"Our view on {w.company}: for {w.period()} the firm " + ", and it ".join(parts) + ". We keep our rating unchanged."


TRAIN_STYLES = [press_release, table, bullets, chat_note, news]
NEW_STYLES = [email, analyst]


def make(rng, count, companies, styles):
    rows, seen = [], set()
    while len(rows) < count:
        style = styles[len(rows) % len(styles)]  # the same number of texts for each style
        report = make_report(rng, companies)
        text = style(Writer(rng, report))
        if text not in seen:
            seen.add(text)
            rows.append({"style": style.__name__, "text": text, "answer": report})
    rng.shuffle(rows)
    return rows


def save(name, rows):
    DATA.mkdir(exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) for row in rows]
    (DATA / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load(name):
    return [json.loads(line) for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


def answer_text(row):
    return to_json(row["answer"])
