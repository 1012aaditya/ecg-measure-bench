"""Build a provisional run from cached replies while evaluation runs are still going.

Keeps only questions that every model has answered (paired, as the leaderboard requires),
normalises and scores them exactly as evaluate.py does, and writes
runs/EXP-00000000-partial/responses.jsonl. The name sorts first, so finished runs
supersede it in scripts/analyze.py.

Usage: python -m scripts.collect_cache --data data/v1 --subset core_v1.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.eval.normalize import normalize
from core.eval.score import score_question


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--subset", default="core_v1.jsonl")
    a = ap.parse_args()
    d = Path(a.data)
    qs = {q["qid"]: q for q in map(json.loads, (d / "questions.jsonl").read_text().splitlines())}
    core = {json.loads(l)["qid"] for l in (d / a.subset).read_text().splitlines() if l}
    reg = {r["image_id"]: r for r in map(json.loads, (d / "registry.jsonl").read_text().splitlines())}
    by = {}
    for f in (d / "cache").glob("*.json"):
        c = json.loads(f.read_text())
        if c.get("qid") in core:
            by[(c["model"], c["qid"])] = c
    models = sorted({m for m, _ in by})
    paired = [q for q in core if all((m, q) in by for m in models)]
    rows = []
    for m in models:
        for qid in paired:
            q, c = qs[qid], by[(m, qid)]
            norm = normalize(c.get("raw"), q["unit"])
            rows.append({"model": m, "qid": qid, "ecg_id": q["ecg_id"], "image_id": q["image_id"], "variant": q["variant"],
                         "seed": reg[q["image_id"]]["seed"], "tier": q["tier"], "param": q["param"], "truth": q["answer"],
                         "abstain_expected": q.get("abstain_expected", False), "prior_solvable": q.get("prior_solvable"),
                         "norm": norm, **score_question(q, norm), "raw": c.get("raw"), "cost_usd": c.get("cost_usd")})
    out = d / "runs" / "EXP-00000000-partial"
    out.mkdir(parents=True, exist_ok=True)
    (out / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "manifest.json").write_text(json.dumps({"experiment_id": out.name, "run_type": "provisional",
                                                   "note": "cached replies, paired across models, while runs continue",
                                                   "models": models, "n_questions": len(paired)}, indent=2))
    print(f"{len(paired)} paired questions x {len(models)} models -> {out}")


if __name__ == "__main__":
    main()
