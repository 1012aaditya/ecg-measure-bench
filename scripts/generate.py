"""Generate, render, verify and write questions for N ECGs.

Each ECG (seed) gives four images: the base (25 mm/s, 10 mm/mV, 300 dpi, 3x4+II,
red grid, no annotation, clean signal), one single-knob print variant, one
signal-noise variant (base print settings) and one photo of the base printout
(image degradation, severity 1-3). The base is the clean twin of all three.
Print variants are verified on their own pixels. Noise and photo variants are
verified on their own pixels when possible (photos after undoing the stored
geometry), otherwise on the clean twin (same truth); `verified_on` records which
and `pixel_status` keeps the image's own result.

Usage: python -m scripts.generate --n 30 --out data/v1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from core.signal.model import generate, GENERATOR_VERSION, RHYTHMS
from core.signal.noise import make_noise, snr_db, NOISE_TYPES, NOISE_VERSION
from core.render.paper import render, annotation_text, RENDERER_VERSION
from core.render.degrade import degrade, DEGRADER_VERSION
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


# Single-knob render variants (Step 2c). 100 dpi is left out: one pixel (10 ms,
# 0.025 mV) is coarser than the 10% P/T boundaries, so it cannot be verified
# from its own pixels; it returns with degradation (2e) using clean-twin truth.
VARIANTS = {
    "speed50": {"speed": 50.0},
    "gain5": {"gain": 5.0},
    "gain20": {"gain": 20.0},
    "dpi150": {"dpi": 150},
    "dpi200": {"dpi": 200},
    "grid_green": {"grid": "green"},
    "grid_blue": {"grid": "blue"},
    "grid_gray": {"grid": "gray"},
    "layout_6x2": {"layout": "6x2+II"},
    "ann_correct": {"annotation": "correct"},
    "ann_trap": {"annotation": "trap"},
}
ANN_FIELDS = ("qtc_f_ms", "qt_ms", "pr_ms", "qrs_ms", "hr_bpm")
TRAP_OFFSET = {"qtc_f_ms": (60, 120), "qt_ms": (60, 120), "pr_ms": (40, 80), "qrs_ms": (40, 80), "hr_bpm": (15, 30)}


def noise_for(seed: int) -> tuple[str, int]:
    """Noise type = seed % 5 (coprime with 9 rhythms and 11 print variants); severity cycles 1-3."""
    return NOISE_TYPES[seed % len(NOISE_TYPES)], 1 + (seed // len(NOISE_TYPES)) % 3


def photo_severity(seed: int, n_rhythms: int = len(RHYTHMS)) -> int:
    """1 + (seed // 9) % 3: every rhythm meets every photo severity within 27 seeds."""
    return 1 + (seed // n_rhythms) % 3


def variant_for(seed: int, n_rhythms: int = len(RHYTHMS)) -> str:
    """seed % 11 (rhythm is seed % 9). 9 and 11 are coprime, so every rhythm meets
    every variant within 99 seeds, and even a small run covers all variants."""
    names = list(VARIANTS)
    return names[seed % len(names)]


def machine_annotation(seed: int, tr: dict, kind: str) -> dict:
    """Printed measurement line: the true values, or one value deliberately wrong (trap)."""
    vals = {k: (None if tr[k] is None else round(tr[k])) for k in ANN_FIELDS}
    out = {"kind": kind, "values": dict(vals), "wrong_field": None}
    if kind == "trap":
        rng = np.random.default_rng([seed, 31])
        fields = [k for k in ANN_FIELDS if vals[k] is not None]
        k = fields[int(rng.integers(len(fields)))]
        lo, hi = TRAP_OFFSET[k]
        delta = rng.uniform(lo, hi) * (1 if rng.random() < 0.5 or vals[k] - hi < 30 else -1)
        out["values"][k] = round(vals[k] + delta)
        out["wrong_field"] = k
        out["true_value"] = vals[k]
    out["text"] = annotation_text(out["values"])
    return out


def agreement_table(reg: list, key) -> list[str]:
    """Agreement per group (key(record) -> name), then overall."""
    groups = {}
    for r in reg:
        groups.setdefault(key(r), []).append(r)
    if len(groups) > 1:
        groups["ALL"] = reg
    lines = []
    for name, rs in groups.items():
        n_ov = sum(bool(r["render"].get("overlap_leads")) for r in rs)
        tries = np.mean([r["signal"].get("tries", 1) for r in rs])
        cal = sum(r["adjudication"].get("calibration", {}).get("status") in ("agree", "not_checked") for r in rs)
        cells = []
        for k in PARAMS:
            scored = [r["adjudication"][k]["status"] for r in rs if r["adjudication"][k]["status"] != "not_applicable"]
            cells.append(f'{np.mean([s == "agree" for s in scored]) * 100:5.1f}%' if scored else "   n/a")
        lines.append(f"  {name:17s} n={len(rs):4d} cal {cal:4d}/{len(rs):<4d} overlap {n_ov:3d} draws {tries:4.2f} | "
                     + " | ".join(cells))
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
        ref = {k: tr[k] for k in PARAMS}
        common = {
            "ecg_id": ecg_id, "seed": seed, "param_seed": p.seed, "split": split_of(seed),
            "generator_version": GENERATOR_VERSION, "renderer_version": RENDERER_VERSION,
            "pixel_version": PIXEL_VERSION,
            "signal": {"rhythm": p.rhythm, "axis_deg": _r(p.axis_deg, 4), "rhythm_params": rhythm_params(p),
                       "tries": tr["tries"], "rejections": tr["rejections"]},
            "truth": {k: _r(v) for k, v in tr.items() if k != "tries" and (v is None or isinstance(v, (int, float)))},
            "scopes": tr["scopes"],
            "beats": _round_tree(tr["beats"], 4),
        }
        base_id = f"{ecg_id}_base"
        vname = variant_for(seed, len(rhythms))
        ntype, nsev = noise_for(seed)
        noise, nmeta = make_noise(t, ntype, nsev, seed)
        nmeta["snr_db"] = snr_db(sig, noise)
        nname = f"noise_{ntype}_s{nsev}"
        base_adj = None
        for variant, settings in (("base", {}), (vname, dict(VARIANTS[vname])), (nname, {})):
            image_id = f"{ecg_id}_{variant}"
            is_noise = variant == nname
            ann = None
            if "annotation" in settings:
                ann = machine_annotation(seed, tr, settings.pop("annotation"))
                settings["annotation"] = ann["text"]
            img = out / "images" / f"{image_id}.png"
            meta = render(t, sig + noise if is_noise else sig, img, **settings)
            try:
                pix, err = measure(str(img)), None
            except Exception as e:  # digitisation failure is recorded, not hidden
                pix, err = None, repr(e)
            adj = adjudicate(tr, pix, err, meta, nmeta if is_noise else None)
            if variant == "base":
                base_adj = adj
            reg.append({
                "image_id": image_id, "variant": variant, "twin_image_id": None if variant == "base" else base_id,
                **common, "image": str(img.relative_to(out)), "render": meta,
                "machine_annotation": None if ann is None else {k: v for k, v in ann.items() if k != "text"},
                "noise": nmeta if is_noise else None,
                "noise_version": NOISE_VERSION,
                "degradation": None,
                "pixel": None if pix is None else _round_tree(pix, 4),
                "adjudication": adj,
            })
            qs += make_questions(image_id, ecg_id, ref, adj, variant, None if variant == "base" else base_id,
                                 verified_by=base_adj if is_noise else None)
            if variant == "base":
                base_img, base_meta, base_rec = img, meta, reg[-1]

        # photo of the base printout (image degradation)
        psev = photo_severity(seed, len(rhythms))
        image_id = f"{ecg_id}_photo_s{psev}"
        pimg = out / "images" / f"{image_id}.jpg"
        dmeta = degrade(str(base_img), str(pimg), psev, seed)
        rect = {"homography": dmeta["homography"], "clean_size": dmeta["clean_size"]}
        try:
            pix, err = measure(str(pimg), rect), None
        except Exception as e:
            pix, err = None, repr(e)
        adj = adjudicate(tr, pix, err, base_meta, None, dmeta)
        reg.append({**{k: v for k, v in base_rec.items() if k not in ("pixel", "adjudication")},
                    "image_id": image_id, "variant": f"photo_s{psev}", "twin_image_id": base_id,
                    "image": str(pimg.relative_to(out)), "degradation": dmeta, "degrader_version": DEGRADER_VERSION,
                    "pixel": None if pix is None else _round_tree(pix, 4), "adjudication": adj})
        qs += make_questions(image_id, ecg_id, ref, adj, f"photo_s{psev}", base_id, verified_by=base_adj)
    (out / "registry.jsonl").write_text("\n".join(json.dumps(r) for r in reg) + "\n")
    (out / "questions.jsonl").write_text("\n".join(json.dumps(q) for q in qs) + "\n")

    print(f"{a.n} ECGs, {len(reg)} images, {len(qs)} questions")
    clean = [r for r in reg if not r["noise"] and not r["degradation"]]
    print("By rhythm (clean images: base + print variants):")
    print("\n".join(agreement_table(clean, lambda r: r["signal"]["rhythm"])))
    print("By variant (all rhythms):           " + " | ".join(f"{k[:7]:>6s}" for k in PARAMS))
    print("\n".join(agreement_table(clean, lambda r: r["variant"])))
    print("Signal noise, pixel on the noisy image (else clean-twin verification):")
    print("\n".join(agreement_table([r for r in reg if r["noise"]],
                                 lambda r: f'{r["noise"]["type"]} s{r["noise"]["severity"]}')))
    print("Photos, pixel after undoing the stored geometry (else clean-twin verification):")
    print("\n".join(agreement_table([r for r in reg if r["degradation"]], lambda r: r["variant"])))
    for kind in ("noise_", "photo_"):
        sel = [q for q in qs if q["variant"].startswith(kind)]
        print(f"Questions on {kind[:-1]} images: {len(sel)} "
              f"({sum(q['verified_on'] == 'image' for q in sel)} verified on the image itself, rest on the clean twin)")


if __name__ == "__main__":
    main()
