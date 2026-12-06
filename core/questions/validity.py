"""Task-validity control sets and the dataset manifest (Step 3).

Controls are written now and run in Step 5 (they need model calls):
  no_image.jsonl       blind check: questions asked WITHOUT the image. If a model still
                       scores, the question leaks its answer (or priors suffice).
  shuffled_image.jsonl shuffled check: the question shown with a different ECG whose
                       answer differs by > 2x the scoring tolerance. Accuracy against the
                       ORIGINAL answer should collapse; against the shown image it should not.
The prior-baseline check needs no model: every question carries prior_guess /
prior_solvable (see core.questions.factory).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from core.questions.factory import FACTORY_VERSION, _tol

N_NO_IMAGE = 200
N_SHUFFLED = 200
CONTROL_SPLIT = "public_test"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def no_image_control(qs: list[dict], n=N_NO_IMAGE, seed=71) -> list[dict]:
    """Stratified by tier: base-image, non-abstention questions of the control split."""
    rng = np.random.default_rng(seed)
    pool = [q for q in qs if q["variant"] == "base" and q["split"] == CONTROL_SPLIT
            and not q["abstain_expected"] and q["answer"] is not None]
    tiers = sorted({q["tier"] for q in pool})
    out = []
    for i, tier in enumerate(tiers):
        g = [q for q in pool if q["tier"] == tier]
        k = min(len(g), n // len(tiers) + (1 if i < n % len(tiers) else 0))
        out += [g[j] for j in sorted(rng.choice(len(g), size=k, replace=False))]
    return [{"control": "no_image", "qid": q["qid"], "tier": q["tier"], "param": q["param"],
             "answer": q["answer"]} for q in out]


def shuffled_control(qs: list[dict], n=N_SHUFFLED, seed=72) -> list[dict]:
    """Numeric T2-T4 base questions paired with another ECG's base image whose verified
    answer differs by more than twice the scoring tolerance."""
    rng = np.random.default_rng(seed)
    pool = [q for q in qs if q["variant"] == "base" and q["split"] == CONTROL_SPLIT
            and q["tier"] in ("T2", "T3", "T4") and q["answer"] is not None and not q["abstain_ok"]]
    by_param = {}
    for q in pool:
        by_param.setdefault(q["param"], []).append(q)
    out = []
    order = rng.permutation(len(pool))
    for i in order:
        q = pool[i]
        cands = [c for c in by_param[q["param"]] if c["ecg_id"] != q["ecg_id"]
                 and abs(c["answer"] - q["answer"]) > 2 * _tol(q["param"], q["answer"])]
        if not cands:
            continue
        c = cands[int(rng.integers(len(cands)))]
        out.append({"control": "shuffled_image", "qid": q["qid"], "param": q["param"],
                    "shown_image_id": c["image_id"], "original_answer": q["answer"], "shown_answer": c["answer"]})
        if len(out) == n:
            break
    return out


def write_controls(out: Path, reg: list[dict], qs: list[dict]) -> dict:
    d = Path(out) / "controls"
    d.mkdir(parents=True, exist_ok=True)
    files = {"no_image.jsonl": no_image_control(qs), "shuffled_image.jsonl": shuffled_control(qs)}
    for name, rows in files.items():
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {k: len(v) for k, v in files.items()}


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _git_dirty():
    """True if tracked code differs from the commit (the manifest then names the parent)."""
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no", "--", "core", "scripts", "configs"],
                                      text=True, stderr=subprocess.DEVNULL)
        return bool(out.strip())
    except Exception:
        return None


def write_manifest(out: Path, reg: list[dict], qs: list[dict], args=None) -> dict:
    """Versions, counts and checksums of everything in the dataset folder."""
    out = Path(out)
    imgs = sorted((out / "images").glob("*"))
    img_hashes = [f"{p.name}:{_sha(p)}" for p in imgs]
    first = reg[0] if reg else {}
    tiers = Counter(q["tier"] for q in qs)
    man = {
        "dataset": out.name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "args": None if args is None else {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()},
        "versions": {k: first.get(k) for k in ("generator_version", "renderer_version", "pixel_version",
                                               "noise_version", "degrader_version")} | {"factory_version": FACTORY_VERSION},
        "counts": {
            "ecgs": len({r["ecg_id"] for r in reg}),
            "images": len(reg),
            "questions": len(qs),
            "by_split_ecgs": dict(Counter(r["split"] for r in reg if r["variant"] == "base")),
            "by_split_questions": dict(Counter(q["split"] for q in qs)),
            "by_rhythm_ecgs": dict(Counter(r["signal"]["rhythm"] for r in reg if r["variant"] == "base")),
            "by_qtc_band_ecgs": dict(Counter(r["signal"]["qtc_band"] for r in reg if r["variant"] == "base")),
            "by_variant_images": dict(Counter(r["variant"].split("_s")[0] if r["variant"].startswith(("noise_", "photo_"))
                                              else r["variant"] for r in reg)),
            "by_tier_questions": dict(sorted(tiers.items())),
            "abstain_expected": sum(q["abstain_expected"] for q in qs),
            "abstain_ok": sum(q["abstain_ok"] for q in qs),
            "verified_on": dict(Counter(q["verified_on"] for q in qs)),
            "prior_solvable_by_tier": {t: round(float(np.mean([q["prior_solvable"] for q in qs if q["tier"] == t])), 3)
                                       for t in sorted(tiers)},
        },
        "sha256": {
            **{p.name: _sha(p) for p in (out / "registry.jsonl", out / "questions.jsonl") if p.exists()},
            **{f"controls/{p.name}": _sha(p) for p in sorted((out / "controls").glob("*.jsonl"))},
            "images": hashlib.sha256("\n".join(img_hashes).encode()).hexdigest(),
        },
        "images_bytes": int(sum(p.stat().st_size for p in imgs)),
    }
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=2) + "\n")
    return man
