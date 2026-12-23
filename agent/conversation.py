"""Local chat with bounded client-supplied conversation history and no persistent server state."""

import atexit
import json
import re
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

MODEL = "unsloth/Qwen3-0.6B-GGUF"
REVISION = "50968a4468ef4233ed78cd7c3de230dd1d61a56b"
FILE = "Qwen3-0.6B-Q4_K_M.gguf"
CONFIG = json.loads(
    (Path(__file__).resolve().parents[1] / "frontend/chat.json").read_text(
        encoding="utf-8"
    )
)


def available():
    return (
        find_spec("llama_cpp") is not None and find_spec("huggingface_hub") is not None
    )


def context(raw):
    if not raw:
        return []
    if len(raw) > 18000:
        raise ValueError("Conversation too long")
    try:
        items = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise ValueError("Invalid conversation") from exc
    if not isinstance(items, list) or len(items) > 4:
        raise ValueError("Invalid conversation")
    for item in items:
        if (
            not isinstance(item, dict)
            or set(item) != {"question", "answer"}
            or not all(isinstance(s, str) and len(s) <= 1400 for s in item.values())
        ):
            raise ValueError("Invalid conversation")
    return items


def quick_reply(query, previous=None):
    math = re.fullmatch(
        r"(?:(?:what is|calculate|solve)\s+)?(-?[0-9]{1,7})\s*([+*×÷/−-])\s*(-?[0-9]{1,7})[?=]?",
        query.strip(),
        re.I,
    )
    if math:
        first, op, second = math.groups()
        a, b = int(first), int(second)
        if op in "/÷" and not b:
            return "Division by zero is undefined. There is no unique number you can multiply by zero to recover the dividend."
        if op == "+":
            desc, result = "sum", a + b
        elif op in "-−":
            desc, result = "difference", a - b
        elif op in "×*":
            desc, result = "product", a * b
        else:
            desc, result = "quotient", a / b
        value = (
            str(int(result))
            if int(result) == result
            else f"approximately {result:.12g}"
        )
        return f"The {desc} is {value}. That’s the result of evaluating {a} {op} ({b})."
    key = re.sub(r"[^a-z0-9 ]", "", query.lower()).strip()
    if previous and re.fullmatch(CONFIG["simplify"], key):
        for label, simple in CONFIG["simple"].items():
            if previous == CONFIG["replies"][label]:
                return simple
    for label, pattern in CONFIG["patterns"].items():
        if re.fullmatch(pattern, key):
            return CONFIG["replies"][label]
    return None


@lru_cache(maxsize=1)
def load():
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama

    path = hf_hub_download(MODEL, FILE, revision=REVISION)
    model = Llama(model_path=path, n_ctx=4096, n_batch=256, n_threads=2, verbose=False)
    atexit.register(model.close)
    return model


def _turn(role, text):
    text = text.replace("<|", "< |").replace("|>", "| >")
    return f"<|im_start|>{role}\n{text}<|im_end|>\n"


def reply(query, history):
    quick = quick_reply(query, history[-1]["answer"] if history else None)
    if quick:
        return quick, "TerraVise guide"
    model = load()
    system = _turn("system", CONFIG["system"])
    # An empty thinking block selects Qwen3's direct response mode.
    prompt = _turn("user", query) + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def fits(content):
        return len(model.tokenize((system + content).encode(), special=True)) <= 3700

    if not fits(prompt):
        raise ValueError("Message too long for the local model")
    for item in reversed(history):
        prefix = _turn("user", item["question"]) + _turn("assistant", item["answer"])
        if not fits(prefix + prompt):
            break
        prompt = prefix + prompt
    result = model.create_completion(
        prompt=system + prompt,
        max_tokens=350,
        temperature=0.35,
        top_p=0.85,
        repeat_penalty=1.1,
        seed=42,
        stop=["<|im_end|>", "<|im_start|>"],
    )
    answer = result["choices"][0]["text"].strip()
    if not answer:
        raise RuntimeError("Empty model response")
    return answer, MODEL
