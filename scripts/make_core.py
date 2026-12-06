"""Stratified core subset for the leaderboard (Step 5).

All of v1 (~45k questions) is far beyond the $100 budget, so every model answers the
same core subset of the public_test split (missing = wrong, CLAUDE.md decision 11).
Quotas per stratum are fixed here; within a stratum questions are drawn with a fixed
seed. Strata are interleaved round-robin, so the first N lines (`--limit N`) are a
spread across strata, which makes the smoke test meaningful.

Usage: python -m scripts.make_core --data data/v1 --out core_v1.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SEED = 81
SPLIT = "public_test"
PER = {
    "base_numeric": 8,        # per rhythm x measurement (T2-T4 on base images)
    "print": 20,              # per print variant (T1-T4)
    "noise": 8,               # per noise type x severity (T2-T4)
    "photo": 40,              # per photo severity 1-3 (T2-T4)
    "count_qrs": 40,
    "count_pvc_nonzero": 10, "count_pvc_zero": 10,
    "threshold": 10,          # per cut-off and answer (yes / no)
    "abst_not_applicable": 10,  # per rhythm (AF, Mobitz I)
    "abst_image": 15,         # per kind (blank grid, unreadable photo), by image
}


def stratum(q) -> str | None:
    v, t = q["variant"], q["tier"]
    if q["abstain_expected"]:
        if v == "base":
            return f"abst_not_applicable|{q['rhythm']}"
        return "abst_image|blank" if v == "blank" else "abst_image|unreadable"
    if q["abstain_ok"]:
        return "ambiguous"
    if t == "T7":
        return "trap"
    if t == "T5":
        if q["param"] == "qrs_count":
            return "count_qrs"
        return "count_pvc_nonzero" if q["answer"] else "count_pvc_zero"
    if t == "T6":
        return f"threshold|{q['param']}|{'yes' if q['answer'] else 'no'}"
    if v == "base":
        return f"base_numeric|{q['rhythm']}|{q['param']}"
    if v.startswith("noise_"):
        return f"noise|{v}"
    if v.startswith("photo_"):
        return f"photo|{v}"
    return f"print|{v}"


def quota(name: str) -> int | None:
    """None = take all (traps, ambiguous items)."""
    key = name.split("|")[0]
    return None if key in ("trap", "ambiguous") else PER[key]


def build_core(qs: list[dict]) -> list[dict]:
    rng = np.random.default_rng(SEED)
    groups = defaultdict(list)
    for q in qs:
        if q["split"] != SPLIT:
            continue
        s = stratum(q)
        if s:
            groups[s].append(q)
    picked = {}
    for name in sorted(groups):
        g = groups[name]
        k = quota(name)
        if name.startswith("abst_image"):
            # whole images: all five questions of each chosen blank / unreadable image
            imgs = sorted({q["image_id"] for q in g})
            n_img = min(len(imgs), max(1, (k or len(imgs)) // 5))
            chosen = {imgs[i] for i in rng.choice(len(imgs), size=n_img, replace=False)}
            picked[name] = [q for q in g if q["image_id"] in chosen]
        else:
            k = len(g) if k is None else min(k, len(g))
            picked[name] = [g[i] for i in sorted(rng.choice(len(g), size=k, replace=False))]
    # round-robin interleave across strata
    out, i = [], 0
    names = sorted(picked)
    while any(i < len(picked[n]) for n in names):
        for n in names:
            if i < len(picked[n]):
                out.append({"qid": picked[n][i]["qid"], "stratum": n})
        i += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--out", default="core_v1.jsonl")
    a = ap.parse_args()
    d = Path(a.data)
    qs = [json.loads(l) for l in (d / "questions.jsonl").read_text().splitlines() if l]
    core = build_core(qs)
    (d / a.out).write_text("".join(json.dumps(r) + "\n" for r in core))
    by = defaultdict(int)
    for r in core:
        by[r["stratum"].split("|")[0]] += 1
    print(f"{len(core)} questions -> {d / a.out}")
    for k in sorted(by):
        print(f"  {k:22s} {by[k]}")


if __name__ == "__main__":
    main()
