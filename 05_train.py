"""Fine-tune the small model with QLoRA, and save the result as a small adapter in output/adapter.

Usage: python 05_train.py [--steps 5]
"""
import argparse
import json
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer
from trl import SFTConfig, SFTTrainer

from dataset import answer_text, load
from model import GB, check_gpu, four_bits
from prompts import END, SHORT, chat_text
from settings import ADAPTER, BASE_MODEL, MAX_LENGTH, OUTPUT, SEED

parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=-1, help="stop after this many updates, for a quick test")
parser.add_argument("--epochs", type=float, default=3, help="how often the model sees the whole training set")
args = parser.parse_args()
check_gpu(2.5)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)


def prepare(name):
    """A prompt and the answer we want. The model is only graded on the answer, never on repeating the prompt."""
    rows = [{"prompt": chat_text(SHORT, row["text"]), "completion": answer_text(row) + END} for row in load(name)]
    longest = max(len(tokenizer(row["prompt"] + row["completion"], add_special_tokens=False)["input_ids"]) for row in rows)
    print(f"{name}: {len(rows)} examples, longest {longest} tokens")
    if longest > MAX_LENGTH:  # a cut-off answer would teach the model to write broken JSON
        raise SystemExit(f"Some examples are longer than MAX_LENGTH ({MAX_LENGTH}). Raise it in settings.py.")
    return Dataset.from_list(rows)


# The LoRA in QLoRA: the base model stays frozen, and we only train small extra matrices next to its layers.
lora = LoraConfig(
    r=16,                         # size of the extra matrices: more can learn more, but needs more memory
    lora_alpha=32,                # how strongly they count
    lora_dropout=0.05,            # switch off 5% at random while training, against learning by heart
    target_modules="all-linear",
    task_type="CAUSAL_LM",
)
config = SFTConfig(
    output_dir=str(OUTPUT / "checkpoints"),
    # use_kernels: optional speed add-ons from the internet. One of them needs a package that fails on Windows.
    model_init_kwargs={"dtype": torch.bfloat16, "device_map": {"": 0}, "use_kernels": False},
    max_length=MAX_LENGTH,
    num_train_epochs=args.epochs,
    max_steps=args.steps,
    per_device_train_batch_size=1,   # one example at a time, to fit in 4 GB
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,   # but update the adapter only after every 8 examples
    activation_checkpointing=True,   # slower, but needs less memory
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    bf16=True,
    logging_steps=10,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=1,
    load_best_model_at_end=True,     # keep the epoch with the lowest validation loss
    metric_for_best_model="eval_loss",
    report_to="none",
    seed=SEED,
)
trainer = SFTTrainer(
    model=BASE_MODEL,
    args=config,
    train_dataset=prepare("train"),
    eval_dataset=prepare("validation"),
    processing_class=tokenizer,
    quantization_config=four_bits(),
    peft_config=lora,
)
trainer.model.print_trainable_parameters()

torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()
trainer.train()
minutes = (time.perf_counter() - start) / 60
loss = trainer.evaluate()["eval_loss"]

# A quick test gets its own folder, so that it never replaces a real adapter.
folder = ADAPTER if args.steps < 0 else OUTPUT / "adapter_quick_test"
trainer.model.save_pretrained(str(folder))
tokenizer.save_pretrained(str(folder))
info = {"base_model": BASE_MODEL, "epochs": args.epochs, "steps": trainer.state.global_step, "minutes": round(minutes, 1),
        "validation_loss": round(loss, 4), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / GB, 2)}
(folder / "training_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
print(f"\nTrained for {minutes:.1f} minutes, using at most {info['peak_vram_gb']} GB of graphics memory. Validation loss: {loss:.4f}")
print(f"Saved to {folder}")
