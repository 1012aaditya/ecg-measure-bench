"""Generate, render, verify and write questions for N ECGs.

Usage: python -m scripts.generate --n 30 --out data/v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.signal.model import generate, GENERATOR_VERSION, RHYTHMS
from core.render.paper import render, RENDERER_VERSION
from core.verify.pixel import measure, PIXEL_VERSION
from core.verify.adjudicate import adjudicate, PARAMS
from core.questions.templates import make_questions


def split_of(seed: int) -> str:
    # Split by ECG identity: deterministic hash of the seed, 70/15/15.
    h = (seed * 2654435761) % 100
    return "public_test" if h < 70 else ("private_test" if h < 85 else "dev")


def _r(v, nd=2):
    return round(v, nd) if isinstance(v, float) else v


def _round_tree(x, nd=4):
    if isinstance(x, dict):
        return {k: _round_tree(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_round_tree(v, nd) for v in x]
    return _r(x, nd)


def rhythm_for(seed: int, rhythms=RHYTHMS) -> str:
    """Rhythm families are sampled evenly: seed i gets rhythms[i % len(rhythms)]."""
    return rhythms[seed % len(rhythms)]


INTERNAL = ("qrs_on_rel", "p_sigma", "fib")


def rhythm_params(p) -> dict:
    return _round_tree({k: v for k, v in p.extra.items() if k not in INTERNAL}, 4)


def stratum(rec) -> str:
    m = rec["render"]
    return (f'{rec["signal"]["rhythm"]} | {m["speed_mm_s"]:g}mm/s {m["gain_mm_mv"]:g}mm/mV '
            f'{m["dpi"]}dpi {m["layout"]}')


def agreement_table(reg: list) -> list[str]:
    """Agreement per stratum (rhythm x render settings), then overall."""
    groups = {}
    for r in reg:
        groups.setdefault(stratum(r), []).append(r)
    if len(groups) > 1:
        groups["ALL"] = reg
    lines = []
    for name, rs in groups.items():
        n_ov = sum(bool(r["render"].get("overlap_leads")) for r in rs)
        tries = np.mean([r["signal"].get("tries", 1) for r in rs])
        lines.append(f"[{name}]  n={len(rs)}  lead overlap {n_ov}/{len(rs)}  mean draws {tries:.2f}")
        for k in PARAMS:
            st = [r["adjudication"][k]["status"] for r in rs]
            scored = [s for s in st if s != "not_applicable"]
            d = np.array([r["adjudication"][k]["diff"] for r in rs if r["adjudication"][k].get("diff") is not None])
            agree = f'{np.mean([s == "agree" for s in scored]) * 100:5.1f}%' if scored else "   n/a"
            gap = f"pixel-math diff mean {d.mean():+6.2f}  max|{np.abs(d).max():.2f}|" if d.size else "no diffs"
            lines.append(f"  {k:9s} agree {agree}   {gap}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="data/v1")
    ap.add_argument("--rhythms", default="all",
                    help="comma list of rhythm families, or 'all' (" + ",".join(RHYTHMS) + ")")
    a = ap.parse_args()
    rhythms = RHYTHMS if a.rhythms == "all" else tuple(a.rhythms.split(","))
    bad = [r for r in rhythms if r not in RHYTHMS]
    if bad:
        raise SystemExit(f"unknown rhythm(s): {bad}")
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    reg, qs = [], []
    for seed in range(a.start, a.start + a.n):
        ecg_id = f"ecg_{seed:06d}"
        p, t, sig, beats, tr = generate(seed, rhythm=rhythm_for(seed, rhythms))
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
            "pixel_version": PIXEL_VERSION,
            "image": str(img.relative_to(out)), "render": meta,
            "signal": {"rhythm": p.rhythm, "axis_deg": _r(p.axis_deg, 4), "rhythm_params": rhythm_params(p),
                       "tries": tr["tries"], "rejections": tr["rejections"]},
            "truth": {k: _r(v) for k, v in tr.items() if k != "tries" and (v is None or isinstance(v, (int, float)))},
            "scopes": tr["scopes"],
            "beats": _round_tree(tr["beats"], 4),
            "pixel": None if pix is None else _round_tree(pix, 4),
            "adjudication": adj,
        }
        reg.append(rec)
        qs += make_questions(ecg_id, ref, adj)
    (out / "registry.jsonl").write_text("\n".join(json.dumps(r) for r in reg) + "\n")
    (out / "questions.jsonl").write_text("\n".join(json.dumps(q) for q in qs) + "\n")

    print(f"{len(reg)} ECGs, {len(qs)} questions")
    print("\n".join(agreement_table(reg)))


if __name__ == "__main__":
    main()
