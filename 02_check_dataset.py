"""Look for mistakes in the data before spending time on training."""
import sys
from collections import Counter

from dataset import answer_text, load
from prompts import SHORT, chat_text
from schema import Report
from scoring import score

sets = {name: load(name) for name in ["train", "validation", "test", "handwritten"]}
problems = []
for name, rows in sets.items():
    for number, row in enumerate(rows, 1):
        try:
            Report.model_validate(row["answer"])
        except ValueError as error:
            problems.append(f"{name} line {number}: {error}")
        if not score(answer_text(row), row["answer"])["perfect"]:
            problems.append(f"{name} line {number}: the correct answer does not get a perfect score")
        if row["answer"]["company"] not in row["text"]:
            problems.append(f"{name} line {number}: the company is not in the text")
        for item in row["answer"]["items"]:  # every amount must really be in the text
            if f"{abs(item['amount']):,}" not in row["text"]:
                problems.append(f"{name} line {number}: {item['amount']} is not in the text")
    longest = max(len(chat_text(SHORT, row["text"]) + answer_text(row)) for row in rows)
    print(f"{name:12} {len(rows):4} examples, longest {longest} characters, styles: {dict(Counter(row['style'] for row in rows))}")

# Leakage: if test texts or companies were in the training data, the test would be too easy.
train_texts = {row["text"] for row in sets["train"]}
train_companies = {row["answer"]["company"] for row in sets["train"]}
for name in ["validation", "test", "handwritten"]:
    same_text = sum(row["text"] in train_texts for row in sets[name])
    same_company = sum(row["answer"]["company"] in train_companies for row in sets[name])
    print(f"{name:12} {same_text} texts and {same_company} companies are also in the training data")
    if same_text or (same_company and name != "validation"):
        problems.append(f"{name} overlaps with the training data")

if problems:
    sys.exit("\nProblems:\n" + "\n".join(problems))
print("\nNo problems found.")
