"""Everything you may want to change, in one place."""
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3-0.6B"  # the small model we fine-tune, from Hugging Face
OLLAMA_MODEL = "qwen3:1.7b"     # a bigger model that is only prompted, never trained
EXPORTED_MODEL = "report-extractor"  # the name our fine-tuned model gets in Ollama

DATA = Path("data")
OUTPUT = Path("output")
ADAPTER = OUTPUT / "adapter"  # the result of training
RESULTS = OUTPUT / "results"

MAX_LENGTH = 512      # longest prompt + answer in tokens. Shorter needs less graphics memory.
MAX_NEW_TOKENS = 300  # the longest answer a model may write
SEED = 42
