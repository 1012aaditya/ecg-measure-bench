"""Rebuild questions, controls and the manifest from an existing registry (no re-rendering).

Usage: python -m scripts.build_questions --data data/v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.questions.factory import build_questions
from core.questions.validity import write_controls, write_manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/sample")
    a = ap.parse_args()
    d = Path(a.data)
    reg = [json.loads(l) for l in (d / "registry.jsonl").read_text().splitlines() if l]
    qs = build_questions(reg)
    (d / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qs))
    print(write_controls(d, reg, qs))
    man = write_manifest(d, reg, qs, None)
    print(json.dumps(man["counts"]["by_tier_questions"]), man["counts"]["questions"], "questions")


if __name__ == "__main__":
    main()
