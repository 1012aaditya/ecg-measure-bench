"""Generate, render and verify N ECGs, then build questions, controls and a manifest.

Each ECG (seed) gives four images: the base (25 mm/s, 10 mm/mV, 300 dpi, 3x4+II,
red grid, no annotation, clean signal), one single-knob print variant, one
signal-noise variant (base print settings) and one photo of the base printout
(image degradation, severity 1-3). The base is the clean twin of all three.
Abstention controls: 1 in 50 ECGs also gets a blank-grid image and 1 in 25 an
unreadable photo (severity 4). QTc is drawn from a band (normal / borderline /
prolonged, 3:2:2 by seed % 7). Questions come from core.questions.factory.

Usage:
  python -m scripts.generate --n 30 --out data/sample            # tracked sample
  python -m scripts.generate --n 1500 --out data/v1 --workers 8   # frozen dataset (images not in git)
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from core.signal.model import generate, GENERATOR_VERSION, RHYTHMS, BAND_ORDER, qtc_band_of
from core.signal.noise import make_noise, snr_db, NOISE_TYPES, NOISE_VERSION
from core.render.paper import render, annotation_text, RENDERER_VERSION
from core.render.degrade import degrade, DEGRADER_VERSION
from core.verify.pixel import measure, PIXEL_VERSION
from core.verify.adjudicate import adjudicate, PARAMS
from core.questions.templates import make_questions  # noqa: F401  (kept for callers)
from core.questions.factory import build_questions, FACTORY_VERSION
from core.questions.validity import write_controls, write_manifest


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


QTC_BAND_CYCLE = ("normal", "normal", "normal", "borderline", "borderline", "prolonged", "prolonged")


def qtc_band_for(seed: int) -> str:
    """seed % 7 (coprime with 9 rhythms, 11 variants, 5 noise types): 3:2:2 normal/borderline/prolonged."""
    return QTC_BAND_CYCLE[seed % 7]


def blank_for(seed: int) -> bool:
    return seed % 50 == 25


def unreadable_for(seed: int) -> bool:
    return seed % 25 == 12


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


def _generate_banded(seed, rhythm):
    """Target band for this seed; fall back to the next lower band if infeasible (e.g. tachy)."""
    band = qtc_band_for(seed)
    for b in BAND_ORDER[:BAND_ORDER.index(band) + 1][::-1]:
        try:
            return generate(seed, rhythm=rhythm, qtc_band=b), band, b
        except RuntimeError:
            continue
    raise RuntimeError(f"no plausible ECG for seed {seed}")


def _measured(img, rect=None):
    try:
        return measure(str(img), rect), None
    except Exception as e:  # digitisation failure is recorded, not hidden
        return None, repr(e)


def process_seed(seed: int, out: str, rhythms: tuple) -> list[dict]:
    """All images and registry rows of one ECG (run in a worker process)."""
    out = Path(out)
    ecg_id = f"ecg_{seed:06d}"
    (p, t, sig, beats, tr), band_target, band_used = _generate_banded(seed, rhythm_for(seed, rhythms))
    common = {
        "ecg_id": ecg_id, "seed": seed, "param_seed": p.seed, "split": split_of(seed),
        "generator_version": GENERATOR_VERSION, "renderer_version": RENDERER_VERSION,
        "pixel_version": PIXEL_VERSION, "noise_version": NOISE_VERSION, "degrader_version": DEGRADER_VERSION,
        "signal": {"rhythm": p.rhythm, "axis_deg": _r(p.axis_deg, 4), "rhythm_params": rhythm_params(p),
                   "qtc_band_target": band_target, "qtc_band_drawn": band_used,
                   "qtc_band": qtc_band_of(tr["qtc_f_ms"]),
                   "tries": tr["tries"], "rejections": tr["rejections"]},
        "truth": {k: _r(v) for k, v in tr.items() if k != "tries" and (v is None or isinstance(v, (int, float)))},
        "scopes": tr["scopes"],
        "beats": _round_tree(tr["beats"], 4),
        "machine_annotation": None, "noise": None, "degradation": None,
    }
    base_id = f"{ecg_id}_base"
    rows = []

    def add(variant, img, meta, pix, err, **kw):
        adj = adjudicate(tr, pix, err, meta, kw.get("noise"), kw.get("degradation"))
        rows.append({"image_id": f"{ecg_id}_{variant}", "variant": variant,
                     "twin_image_id": None if variant == "base" else base_id,
                     **common, **kw, "image": str(Path(img).relative_to(out)), "render": meta,
                     "pixel": None if pix is None else _round_tree(pix, 4), "adjudication": adj})

    # base and print variant
    vname = variant_for(seed, len(rhythms))
    for variant, settings in (("base", {}), (vname, dict(VARIANTS[vname]))):
        ann = None
        if "annotation" in settings:
            ann = machine_annotation(seed, tr, settings.pop("annotation"))
            settings["annotation"] = ann["text"]
        img = out / "images" / f"{ecg_id}_{variant}.png"
        meta = render(t, sig, img, **settings)
        if variant == "base":
            base_img, base_meta = img, meta
        add(variant, img, meta, *_measured(img),
            machine_annotation=None if ann is None else {k: v for k, v in ann.items() if k != "text"})

    # signal noise (base print settings)
    ntype, nsev = noise_for(seed)
    noise, nmeta = make_noise(t, ntype, nsev, seed)
    nmeta["snr_db"] = snr_db(sig, noise)
    img = out / "images" / f"{ecg_id}_noise_{ntype}_s{nsev}.png"
    meta = render(t, sig + noise, img)
    add(f"noise_{ntype}_s{nsev}", img, meta, *_measured(img), noise=nmeta)

    # photo of the base printout; plus the unreadable photo control
    sevs = [photo_severity(seed, len(rhythms))] + ([4] if unreadable_for(seed) else [])
    for sev in sevs:
        img = out / "images" / f"{ecg_id}_photo_s{sev}.jpg"
        dmeta = degrade(str(base_img), str(img), sev, seed)
        rect = {"homography": dmeta["homography"], "clean_size": dmeta["clean_size"]}
        add(f"photo_s{sev}", img, base_meta, *_measured(img, rect), degradation=dmeta)

    # blank grid control
    if blank_for(seed):
        img = out / "images" / f"{ecg_id}_blank.png"
        meta = render(t, sig, img, traces=False)
        add("blank", img, meta, *_measured(img))
    return rows


def print_tables(reg, qs, n):
    print(f"{n} ECGs, {len(reg)} images, {len(qs)} questions")
    clean = [r for r in reg if not r["noise"] and not r["degradation"] and r["variant"] != "blank"]
    print("By rhythm (clean images: base + print variants):")
    print("\n".join(agreement_table(clean, lambda r: r["signal"]["rhythm"])))
    print("By variant (all rhythms):           " + " | ".join(f"{k[:7]:>6s}" for k in PARAMS))
    print("\n".join(agreement_table(clean, lambda r: r["variant"])))
    print("Signal noise, pixel on the noisy image (else clean-twin verification):")
    print("\n".join(agreement_table([r for r in reg if r["noise"]],
                                 lambda r: f'{r["noise"]["type"]} s{r["noise"]["severity"]}')))
    print("Photos, pixel after undoing the stored geometry (else clean-twin verification):")
    print("\n".join(agreement_table([r for r in reg if r["degradation"]], lambda r: r["variant"])))
    by_tier = {}
    for q in qs:
        by_tier.setdefault(q["tier"], []).append(q)
    print("Questions by tier:  n | abstain_expected | abstain_ok | prior_solvable | verified on twin")
    for tier in sorted(by_tier):
        g = by_tier[tier]
        print(f"  {tier}  {len(g):6d} | {sum(q['abstain_expected'] for q in g):6d} | {sum(q['abstain_ok'] for q in g):5d} | "
              f"{100 * sum(q['prior_solvable'] for q in g) / len(g):5.1f}% | {sum(q['verified_on'] == 'clean_twin' for q in g):6d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", default="data/sample")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--rhythms", default="all",
                    help="comma list of rhythm families, or 'all' (" + ",".join(RHYTHMS) + ")")
    a = ap.parse_args()
    rhythms = RHYTHMS if a.rhythms == "all" else tuple(a.rhythms.split(","))
    bad = [r for r in rhythms if r not in RHYTHMS]
    if bad:
        raise SystemExit(f"unknown rhythm(s): {bad}")
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.start, a.start + a.n))
    if a.workers > 1:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        with ProcessPoolExecutor(a.workers) as ex:
            parts = list(ex.map(process_seed, seeds, [str(out)] * len(seeds), [rhythms] * len(seeds), chunksize=4))
    else:
        parts = [process_seed(s, str(out), rhythms) for s in seeds]
    reg = [r for rows in parts for r in rows]
    qs = build_questions(reg)
    (out / "registry.jsonl").write_text("\n".join(json.dumps(r) for r in reg) + "\n")
    (out / "questions.jsonl").write_text("\n".join(json.dumps(q) for q in qs) + "\n")
    write_controls(out, reg, qs)
    write_manifest(out, reg, qs, a)
    print_tables(reg, qs, a.n)


if __name__ == "__main__":
    main()
