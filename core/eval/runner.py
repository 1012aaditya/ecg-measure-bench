"""Model runner (LiteLLM) with the single primary prompt, cache and manifest."""
from __future__ import annotations

import base64
import hashlib
import json
import time
from pathlib import Path

PROMPT_VERSION = "v3"  # v3: yes/no answers; v2: layout-neutral (3x4 and 6x2 printouts)
PRIMARY_PROMPT = """You are shown a standard 12-lead ECG printout with a lead II rhythm strip.
Read the paper speed and gain from the image itself.

Task: {question}

You may reason briefly first. Then end your reply with exactly one JSON object on its own line:
{{"value": <number, true/false for yes/no questions, or null>, "unit": "{unit}", "measurable": <true|false>, "confidence": <0-100>}}
Use "measurable": false and "value": null if the image does not allow a reliable measurement."""


def _b64(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()


def _mime(path: str) -> str:
    return "image/jpeg" if Path(path).suffix.lower() in (".jpg", ".jpeg") else "image/png"


def image_hash(path: str) -> str:
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Decoding: the 5.5-generation Claude models reject sampling parameters (temperature,
# top_p, top_k -> HTTP 400), so none are sent; thinking is on by default and its tokens
# count toward max_tokens, hence the generous cap. Effort is left at each model's default.
MAX_TOKENS = 8000
DECODING = {"sampling": "model default (sampling params not sent)", "max_tokens": MAX_TOKENS,
            "effort": "model default", "thinking": "model default"}


def load_dotenv(path: str = ".env") -> None:
    """Read KEY=VALUE lines from .env into os.environ (never overrides an existing value)."""
    import os
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip().removeprefix("export ").strip(), v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def call_model(model: str, image_path: str, question: dict, cache_dir: Path, max_tokens=MAX_TOKENS) -> dict:
    import litellm
    prompt = PRIMARY_PROMPT.format(question=question["text"], unit=question["unit"])
    key = hashlib.sha256(f"{model}|{PROMPT_VERSION}|{max_tokens}|{image_hash(image_path)}|{prompt}".encode()).hexdigest()
    cache = cache_dir / f"{key}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    msg = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:{_mime(image_path)};base64,{_b64(image_path)}"}},
        {"type": "text", "text": prompt},
    ]}]
    t0 = time.time()
    r = litellm.completion(model=model, messages=msg, max_tokens=max_tokens)
    try:
        cost = litellm.completion_cost(completion_response=r)
    except Exception:  # model missing from LiteLLM's price table
        cost = None
    out = {
        "model": model,
        "qid": question["qid"],
        "raw": r.choices[0].message.content,
        "finish_reason": r.choices[0].finish_reason,
        "latency_s": round(time.time() - t0, 2),
        "usage": {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens},
        "cost_usd": cost,
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out))
    return out
