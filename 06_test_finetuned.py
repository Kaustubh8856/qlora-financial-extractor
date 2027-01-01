"""Test the small model before and after fine-tuning, on texts it has never seen.

Usage: python 06_test_finetuned.py [--limit 3]
"""
import argparse
import sys

from model import ask, load
from results import run, show, show_mistake
from settings import ADAPTER

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, help="use only the first texts of each set, for a quick test")
args = parser.parse_args()
if not (ADAPTER / "adapter_config.json").exists():
    sys.exit(f"No adapter in {ADAPTER}. Run 05_train.py first.")

model, tokenizer = load(ADAPTER)
results = {}
# With the adapter switched off, this is exactly the model we started from.
with model.disable_adapter():
    for prompt in ["short", "rules"]:
        name = f"qwen3-0.6b, {prompt}{' prompt' if prompt == 'short' else ''}"
        results[name] = run(name, lambda text: ask(model, tokenizer, prompt, text), args.limit)
name = "qwen3-0.6b fine-tuned, short prompt"
results[name] = run(name, lambda text: ask(model, tokenizer, "short", text), args.limit)

show(results)
show_mistake(results[name])
