"""How far do we get with prompting alone? Test a model in Ollama that was not fine-tuned.

Usage: python 04_measure_prompting.py [model] [--limit 3]
"""
import argparse

from llm import ask, check
from results import run, show, show_mistake
from settings import OLLAMA_MODEL

parser = argparse.ArgumentParser()
parser.add_argument("model", nargs="?", default=OLLAMA_MODEL)
parser.add_argument("--limit", type=int, help="use only the first texts of each set, for a quick test")
args = parser.parse_args()
check(args.model)

results = {
    f"{args.model}, short prompt": lambda text: ask(args.model, "short", text),
    f"{args.model}, rules": lambda text: ask(args.model, "rules", text),
    # Ollama can force the shape of the reply. This is the strongest rival of fine-tuning.
    f"{args.model}, rules + forced schema": lambda text: ask(args.model, "rules", text, force_schema=True),
}
results = {name: run(name, function, args.limit) for name, function in results.items()}
show(results)
show_mistake(results[f"{args.model}, rules + forced schema"])
