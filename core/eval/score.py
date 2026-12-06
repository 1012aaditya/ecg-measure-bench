"""Scoring against verified references, with seed-clustered bootstrap CIs."""
from __future__ import annotations

import numpy as np
import yaml
from pathlib import Path

TOL = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "tolerances.yaml").read_text())["scoring"]


def tolerance(param: str, truth: float) -> float:
    t = TOL[param]
    return max(t["abs"], t.get("pct", 0) * truth)


def score_item(param: str, truth: float, norm: dict) -> dict:
    if norm["status"] != "answered":
        return {"correct": False, "abs_err": None, "signed_err": None, "status": norm["status"]}
    err = norm["value"] - truth
    return {"correct": abs(err) <= tolerance(param, truth), "abs_err": abs(err),
            "signed_err": err, "status": "answered"}


def score_question(q: dict, norm: dict) -> dict:
    """Score one normalised reply against a question (any tier).

    abstain_expected: correct only if the model abstained (any value is wrong).
    abstain_ok:       abstaining is 'excused' (excluded from accuracy, reported separately).
    yes/no:           exact; counts, speed, gain: exact; intervals and rate: tolerance.
    """
    st = norm["status"]
    base = {"status": st, "abs_err": None, "signed_err": None, "excused": False}
    if q.get("abstain_expected"):
        return {**base, "correct": st == "abstained"}
    if st == "abstained" and q.get("abstain_ok"):
        return {**base, "correct": False, "excused": True}
    if st != "answered":
        return {**base, "correct": False}
    if q.get("answer_type") == "bool":
        return {**base, "correct": norm["value"] is q["answer"]}
    return {**base, **score_item(q["param"], q["answer"], norm)}


def clustered_ci(values: np.ndarray, clusters: np.ndarray, n_boot=2000, seed=0):
    """Bootstrap the mean by resampling whole ECGs (clusters)."""
    rng = np.random.default_rng(seed)
    ids = np.unique(clusters)
    groups = [values[clusters == c] for c in ids]
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        stats.append(np.concatenate([groups[i] for i in pick]).mean())
    return float(np.mean(values)), float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))
