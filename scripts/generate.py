"""Generate, render, verify and write questions for N ECGs.

Usage: python -m scripts.generate --n 30 --out data/v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.signal.model import generate, params_dict
from core.render.paper import render
from core.verify.pixel import measure
from core.verify.adjudicate import adjudicate, PARAMS
from core.questions.templates import make_questions

GENERATOR_VERSION = "v1"
RENDERER_VERSION = "v1"


def split_of(seed: int) -> str:
    # Split by ECG identity: deterministic hash of the seed, 70/15/15.
    h = (seed * 2654435761) % 100
    return "public_test" if h < 70 else ("private_test" if h < 85 else "dev")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="data/v1")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    reg, qs = [], []
    for seed in range(a.start, a.start + a.n):
        ecg_id = f"ecg_{seed:06d}"
        p, t, sig, anchors, tr = generate(seed)
        img = out / "images" / f"{ecg_id}.png"
        meta = render(t, sig, img)
        try:
            pix, err = measure(str(img)), None
        except Exception as e:  # digitisation failure is recorded, not hidden
            pix, err = None, repr(e)
        adj = adjudicate(tr, pix, err)
        ref = {k: tr[k] for k in PARAMS}
        rec = {
            "ecg_id": ecg_id, "seed": seed, "param_seed": p.seed, "split": split_of(seed),
            "generator_version": GENERATOR_VERSION, "renderer_version": RENDERER_VERSION,
            "image": str(img.relative_to(out)), "render": meta,
            "signal": {"rhythm": "normal_sinus", "axis_deg": p.axis_deg},
            "truth": {k: round(v, 2) for k, v in tr.items() if isinstance(v, (int, float))},
            "pixel": None if pix is None else {k: (round(v, 2) if isinstance(v, float) else v) for k, v in pix.items()},
            "adjudication": adj,
        }
        reg.append(rec)
        qs += make_questions(ecg_id, ref, adj)
    (out / "registry.jsonl").write_text("\n".join(json.dumps(r) for r in reg) + "\n")
    (out / "questions.jsonl").write_text("\n".join(json.dumps(q) for q in qs) + "\n")

    agree = {k: np.mean([r["adjudication"][k]["status"] == "agree" for r in reg]) for k in PARAMS}
    diffs = {k: [r["adjudication"][k].get("diff") for r in reg if r["adjudication"][k].get("diff") is not None] for k in PARAMS}
    print(f"{len(reg)} ECGs, {len(qs)} questions")
    for k in PARAMS:
        d = np.array(diffs[k])
        print(f"  {k:9s} agree {agree[k]*100:5.1f}%   pixel-math diff mean {d.mean():+6.2f}  max|{np.abs(d).max():.2f}|")


if __name__ == "__main__":
    main()
