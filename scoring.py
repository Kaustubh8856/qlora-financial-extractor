"""Compare a model's answer with the correct JSON."""
import json
import re

from pydantic import ValidationError

from schema import Report


def parse(answer):
    """Return the JSON in an answer, or None."""
    try:
        return json.loads(answer)
    except json.JSONDecodeError:
        return None


def without_fences(answer):
    """Remove the ```json ... ``` that chat models like to add."""
    return re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", answer)


def facts(report):
    """Cut the JSON into separate facts, so that a partly correct answer gets partial credit."""
    if not isinstance(report, dict):
        return set()
    found = {(name, str(report[name]).strip().lower()) for name in ["company", "currency", "unit"] if name in report}
    period = report.get("period")
    if isinstance(period, dict):
        found |= {(f"period.{name}", str(period[name]).lower()) for name in ["type", "quarter", "year"] if name in period}
    items = report.get("items")
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and "name" in item:
            for name in ["amount", "change_percent"]:
                if name in item:
                    found.add((f"{item['name']}.{name}", number(item[name])))
    return found


def number(value):
    """12, 12.0 and "12" are the same fact. If the type is wrong, the schema check already says so."""
    try:
        return f"{float(value):g}" if abs(float(value)) < 1000 else f"{float(value):.2f}"
    except (TypeError, ValueError):
        return str(value).lower()


def score(answer, correct):
    strict = parse(answer)
    try:
        Report.model_validate(strict)
        fits = strict is not None
    except ValidationError:
        fits = False
    # Facts are read without the code fences: this number is about the content, not the format.
    found, wanted = facts(parse(without_fences(answer))), facts(correct)
    return {
        "valid_json": strict is not None,    # could json.loads read the reply exactly as it was written?
        "valid_schema": fits,                # and does it have exactly our fields and types?
        "perfect": fits and strict == correct,  # and is every value correct, in the right order?
        "right": len(found & wanted), "found": len(found), "wanted": len(wanted),
    }


def summarize(rows):
    """Turn many scores into one line of results."""
    right, found, wanted = (sum(row[key] for row in rows) for key in ["right", "found", "wanted"])
    precision = right / found if found else 0  # how much of what the model said is correct
    recall = right / wanted if wanted else 0   # how much of what it should say did it say
    seconds = sorted(row["seconds"] for row in rows)
    return {
        "valid_json": sum(row["valid_json"] for row in rows) / len(rows),
        "valid_schema": sum(row["valid_schema"] for row in rows) / len(rows),
        "perfect": sum(row["perfect"] for row in rows) / len(rows),
        "f1": 2 * precision * recall / (precision + recall) if right else 0,
        "seconds": seconds[len(seconds) // 2],
    }
