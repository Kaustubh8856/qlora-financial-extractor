"""Run a set of questions, save every answer, and print the scores."""
import json
import sys

from dataset import load
from scoring import score, summarize
from settings import RESULTS

sys.stdout.reconfigure(encoding="utf-8")
HEADER = f"{'':44}valid JSON  fits schema  perfect    F1  median time"


def run(name, ask, limit=None):
    """`ask` is a function that gets a text and returns (answer, seconds)."""
    answers = []
    for set_name in ["test", "handwritten"]:
        for row in load(set_name)[:limit]:
            answer, seconds = ask(row["text"])
            answers.append({"set": set_name, "style": row["style"], "text": row["text"], "answer": answer,
                            "correct": row["answer"], "seconds": seconds} | score(answer, row["answer"]))
            print(f"\r{name}: {len(answers)} answers", end="", flush=True)
    print()
    if limit is None:  # a quick test must not replace real results
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / f"{name.replace(':', '-')}.json").write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
    return answers


def line(name, rows):
    s = summarize(rows)
    return f"{name:44}{s['valid_json']:10.0%}  {s['valid_schema']:11.0%}  {s['perfect']:7.0%}  {s['f1']:4.0%}  {s['seconds']:9.2f} s"


def show(results):
    """results: name -> answers"""
    for set_name in ["test", "handwritten"]:
        print(f"\n{set_name} set\n{HEADER}")
        for name, answers in results.items():
            print(line(name, [row for row in answers if row["set"] == set_name]))


def show_mistake(answers):
    """Print the first answer that is not perfect. Reading mistakes teaches more than the averages."""
    for row in answers:
        if not row["perfect"]:
            print(f"\nA mistake:\n{row['text']}\n\nModel:   {row['answer']}\nCorrect: {json.dumps(row['correct'], ensure_ascii=False)}")
            return
