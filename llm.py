"""Ask a model that runs in Ollama."""
import sys
import time

import ollama

from prompts import END, PROMPTS, chat_text
from schema import Report
from settings import MAX_NEW_TOKENS


def ask(model, prompt, text, force_schema=False):
    """Return (answer, seconds). raw=True sends our text as it is, without Ollama's own template."""
    start = time.perf_counter()
    response = ollama.generate(
        model=model, prompt=chat_text(PROMPTS[prompt], text), raw=True,
        format=Report.model_json_schema() if force_schema else None,
        options={"temperature": 0, "num_ctx": 2048, "num_predict": MAX_NEW_TOKENS, "stop": [END]},
    )
    return response.response, time.perf_counter() - start


def check(model):
    """Stop with a clear message if Ollama is off or the model is missing, and load the model once."""
    try:
        ollama.show(model)
        ollama.generate(model=model, options={"num_ctx": 2048})
    except ConnectionError:
        sys.exit("Ollama is not running. Start the Ollama app and try again.")
    except ollama.ResponseError as error:
        sys.exit(f"{model}: {error.error}. Run: ollama pull {model}")
