"""Load the small model in 4 bits, with or without our adapter, and let it answer. Needs an NVIDIA graphics card."""
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from prompts import PROMPTS, chat_text
from settings import BASE_MODEL, MAX_NEW_TOKENS

GB = 1024 ** 3


def check_gpu(need_gb):
    if not torch.cuda.is_available():
        sys.exit("PyTorch found no NVIDIA graphics card. Check the PyTorch step in the README.")
    free = torch.cuda.mem_get_info()[0] / GB
    if free < need_gb:
        sys.exit(f"Only {free:.1f} GB of graphics memory is free, and this needs about {need_gb} GB. "
                 "Close other programs that use the graphics card. Ollama models are unloaded with: ollama stop <model>")


def four_bits():
    """The Q in QLoRA: store the frozen base model in 4 bits instead of 16, to save memory."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",              # 16 possible values, spaced to fit how model weights are spread
        bnb_4bit_use_double_quant=True,         # also compress the scaling numbers, saves a bit more
        bnb_4bit_compute_dtype=torch.bfloat16,  # calculate in 16 bits; only the storage is 4 bits
    )


def load(adapter=None):
    check_gpu(1.5)
    # use_kernels: optional speed add-ons from the internet. One of them needs a package that fails on Windows.
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, quantization_config=four_bits(), dtype=torch.bfloat16,
                                                 device_map={"": 0}, use_kernels=False)
    if adapter:
        model = PeftModel.from_pretrained(model, str(adapter))
    return model.eval(), AutoTokenizer.from_pretrained(BASE_MODEL)


@torch.no_grad()
def ask(model, tokenizer, prompt, text):
    """Return (answer, seconds). No randomness, so the same text always gives the same answer."""
    start = time.perf_counter()
    tokens = tokenizer(chat_text(PROMPTS[prompt], text), return_tensors="pt", add_special_tokens=False).to(model.device)
    output = model.generate(**tokens, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None,
                            pad_token_id=tokenizer.pad_token_id)
    answer = tokenizer.decode(output[0, tokens["input_ids"].shape[1]:], skip_special_tokens=True)
    return answer, time.perf_counter() - start
