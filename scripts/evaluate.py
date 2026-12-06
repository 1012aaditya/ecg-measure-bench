"""Run models on the question set, normalise, score, and write a manifest.

Usage:
  export ANTHROPIC_API_KEY=...
  python -m scripts.evaluate --data data/v1 --models anthropic/claude-haiku-5-5 --limit 10
  python -m scripts.evaluate --data data/v1 --models anthropic/claude-haiku-5-5,anthropic/claude-sonnet-5-5,anthropic/claude-opus-5-5
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from core.eval.runner import call_model, image_hash, load_dotenv, PROMPT_VERSION, DECODING
from core.eval.normalize import normalize, RULES_VERSION
from core.eval.score import score_question, clustered_ci


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def _versions(reg: dict, key: str):
    """Version(s) the dataset was built with, read from the registry (not the current code)."""
    vs = sorted({r.get(key) for r in reg.values() if r.get(key)})
    return vs[0] if len(vs) == 1 else (vs or None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--models", required=True)
    ap.add_argument("--split", default="public_test")
    ap.add_argument("--subset", default=None, help="question subset file in the data folder, e.g. core_v1.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="max questions (smoke test); with --subset the first N are stratified")
    ap.add_argument("--budget", type=float, default=5.0, help="stop when spend (USD) passes this")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    load_dotenv()

    data = Path(a.data)
    reg = {r["image_id"]: r for r in map(json.loads, (data / "registry.jsonl").read_text().splitlines())}
    qs = [q for q in map(json.loads, (data / "questions.jsonl").read_text().splitlines())
          if reg[q["image_id"]]["split"] == a.split]
    if a.subset:
        order = [json.loads(l)["qid"] for l in (data / a.subset).read_text().splitlines() if l]
        by_qid = {q["qid"]: q for q in qs}
        qs = [by_qid[i] for i in order if i in by_qid]
    if a.limit:
        qs = qs[: a.limit]

    exp_id = "EXP-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = data / "runs" / exp_id
    run_dir.mkdir(parents=True)
    models = a.models.split(",")
    manifest = {
        "experiment_id": exp_id, "run_type": "leaderboard", "dataset_version": data.name,
        **{k: _versions(reg, k) for k in ("generator_version", "renderer_version", "pixel_version")},
        "degrader_version": None,
        "prompt_version": PROMPT_VERSION, "normalizer_version": RULES_VERSION,
        "models": models, "decoding": DECODING, "subset": a.subset,
        "split": a.split, "n_questions": len(qs), "started_at": datetime.now().astimezone().isoformat(),
        "git_commit": git_commit(),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    spent = 0.0
    rows = []
    cache = data / "cache"
    for model in models:
        def job(q):
            img = str(data / reg[q["image_id"]]["image"])
            for attempt in range(3):
                try:
                    return q, img, call_model(model, img, q, cache)
                except Exception as e:  # rate limit / transient
                    err = repr(e)
                    time.sleep(5 * (attempt + 1))
            return q, img, {"model": model, "qid": q["qid"], "raw": None, "error": err, "cost_usd": 0}

        # Submit in small chunks so the budget check can stop the run (ex.map would queue everything).
        chunks = [qs[i:i + a.workers * 2] for i in range(0, len(qs), a.workers * 2)]
        results = []
        with ThreadPoolExecutor(a.workers) as ex:
            for ch in chunks:
                if spent > a.budget:
                    break
                for item in ex.map(job, ch):
                    spent += item[2].get("cost_usd") or 0
                    results.append(item)
            for q, img, resp in results:
                norm = normalize(resp.get("raw"), q["unit"])
                sc = score_question(q, norm)
                rows.append({"model": model, "qid": q["qid"], "ecg_id": q["ecg_id"], "image_id": q["image_id"],
                             "variant": q["variant"], "seed": reg[q["image_id"]]["seed"], "tier": q["tier"],
                             "param": q["param"], "truth": q["answer"], "image_hash": image_hash(img),
                             "abstain_expected": q.get("abstain_expected", False),
                             "prior_solvable": q.get("prior_solvable"),
                             "norm": norm, **sc, "raw": resp.get("raw"), "cost_usd": resp.get("cost_usd")})
        if spent > a.budget:
            print(f"Budget {a.budget} USD reached after {len(results)} questions on {model}, stopping.")
            break

    (run_dir / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    # Report: per model, per tier and measurement (abstention items separately),
    # seed-clustered CI; excused abstentions (ambiguous boundary) are left out of accuracy.
    lines = [f"# {exp_id}  ({len(qs)} questions, spent ${spent:.2f})", "",
             "| Model | Tier | Measure | n | Accuracy (95% CI) | Acc. not prior-solvable | MAE | Signed bias | Non-answers |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for model in models:
        keys = sorted({(r["tier"], r["param"], r["abstain_expected"]) for r in rows if r["model"] == model})
        for tier, param, abst in keys:
            rs = [r for r in rows if r["model"] == model and r["tier"] == tier and r["param"] == param
                  and r["abstain_expected"] == abst and not r.get("excused")]
            if not rs:
                continue
            acc = np.array([r["correct"] for r in rs], float)
            m, lo, hi = clustered_ci(acc, np.array([r["seed"] for r in rs]))
            hard = [r["correct"] for r in rs if r.get("prior_solvable") is False]
            hard_s = f"{100 * np.mean(hard):.0f}% (n={len(hard)})" if hard else "-"
            ans = [r for r in rs if r["abs_err"] is not None]
            mae = np.mean([r["abs_err"] for r in ans]) if ans else float("nan")
            bias = np.mean([r["signed_err"] for r in ans]) if ans else float("nan")
            name = f"{param} (abstain expected)" if abst else param
            lines.append(f"| {model} | {tier} | {name} | {len(rs)} | {m*100:.0f}% ({lo*100:.0f}-{hi*100:.0f}) | "
                         f"{hard_s} | {mae:.1f} | {bias:+.1f} | {sum(r['status'] != 'answered' for r in rs)} |")
    report = "\n".join(lines)
    (run_dir / "report.md").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
