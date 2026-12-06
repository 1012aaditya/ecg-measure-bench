"""Benchmark factory (Step 3): registry rows -> questions for tiers T1-T7, abstention
items, and the prior-baseline task-validity flag. Pure function of the registry, so
questions can be rebuilt without re-rendering (`python -m scripts.build_questions`).

Tiers
  T1 scale reading  paper speed, gain                      base + print variants
  T2 rate           heart rate                             all images
  T3 intervals      PR, QRS, QT                            all images
  T4 QTc            Fridericia QTc                         all images
  T5 counting       QRS complexes, PVCs on the strip       base
  T6 thresholds     yes/no clinical cut-offs               base
  T7 traps          the wrong printed value on a trap      ann_trap variants
Verification
  A numeric reference is used only if the pixel pipeline agreed on this image (print
  variants, base) or, for noise and photo variants, on this image or its clean twin.
  T1 needs the calibration read to agree; T5 needs the pixel count to match.
Abstention
  abstain_expected  PR without P waves (AF) or varying beat to beat (Mobitz I);
                    blank grid images; unreadable photos (needs human audit)
  abstain_ok        ambiguous boundaries (math and pixel disagree, cause ambiguous_boundary):
                    the reference stands, but abstaining is not counted wrong
Task validity
  prior_guess / prior_solvable: the "normal ECG" answer and whether it already scores
  correct; the headline should also be reported on prior_solvable == False items.
"""
from __future__ import annotations

from core.questions.templates import TEMPLATES as NUMERIC
from core.verify.adjudicate import PARAMS, TOL

FACTORY_VERSION = "v1"

SCALE = {
    "paper_speed_mm_s": ("T1", "What paper speed was this ECG recorded at, in mm/s? Read it from the "
                               "calibration pulse and the grid, not only from printed text.", "mm/s"),
    "gain_mm_mv": ("T1", "What is the amplitude gain of this ECG, in mm/mV? Use the height of the "
                         "calibration pulse.", "mm/mV"),
}
COUNTS = {
    "qrs_count": ("T5", "How many QRS complexes are on the lead II rhythm strip (the full-width strip "
                        "at the bottom)? Count every complete QRS complex.", "count"),
    "pvc_count": ("T5", "How many premature ventricular complexes (early, wide QRS complexes without a "
                        "preceding P wave) are on the lead II rhythm strip? Answer 0 if there are none.", "count"),
}
# (param, comparison, threshold, question)
THRESHOLDS = {
    "qtc_gt_470": ("qtc_f_ms", ">", 470, "Is the QTc (Fridericia) longer than 470 ms?"),
    "qtc_ge_500": ("qtc_f_ms", ">=", 500, "Is the QTc (Fridericia) 500 ms or longer?"),
    "pr_gt_200": ("pr_ms", ">", 200, "Is the PR interval longer than 200 ms?"),
    "qrs_ge_120": ("qrs_ms", ">=", 120, "Is the QRS duration 120 ms or longer?"),
    "hr_lt_60": ("hr_bpm", "<", 60, "Is the heart rate below 60 beats per minute?"),
    "hr_gt_100": ("hr_bpm", ">", 100, "Is the heart rate above 100 beats per minute?"),
}
# The "normal ECG" a model answering from priors would give.
PRIOR = {"hr_bpm": 75.0, "pr_ms": 160.0, "qrs_ms": 90.0, "qt_ms": 400.0, "qtc_f_ms": 420.0,
         "paper_speed_mm_s": 25.0, "gain_mm_mv": 10.0, "qrs_count": 12, "pvc_count": 0}
COUNT_EDGE_S = (9.80, 10.10)   # a QRS this close to the strip end is half drawn: no count question
STRIP_S = 10.0


def _tol(param, truth):
    t = TOL["scoring"][param]
    return max(t["abs"], t.get("pct", 0) * abs(truth))


def _prior_ok(param, answer, kind):
    if answer is None:
        return False
    if kind == "bool":
        return answer is False
    return abs(PRIOR[param] - answer) <= _tol(param, answer)


def _q(row, key, tier, text, unit, answer, kind, **extra):
    q = {
        "qid": f"{row['image_id']}-{key}", "image_id": row["image_id"], "ecg_id": row["ecg_id"],
        "seed": row["seed"], "split": row["split"], "variant": row["variant"],
        "twin_image_id": row.get("twin_image_id"), "rhythm": row["signal"]["rhythm"],
        "tier": tier, "param": key, "scope": "global", "text": text, "unit": unit,
        "answer": answer, "answer_type": kind,
        "abstain_expected": False, "abstain_ok": False, "abstention_reason": None,
        "verified_on": "image", "pixel_status": None, "trap": None, "needs_audit": False,
    }
    q.update(extra)
    if q["abstain_expected"]:
        q["prior_guess"], q["prior_solvable"] = PRIOR.get(extra.get("prior_param", key)), False
    else:
        q["prior_guess"] = False if kind == "bool" else PRIOR.get(extra.get("prior_param", key))
        q["prior_solvable"] = _prior_ok(extra.get("prior_param", key), answer, kind)
    q.pop("prior_param", None)
    return q


def _kind(row) -> str:
    v = row["variant"]
    if v == "base":
        return "base"
    if v == "blank":
        return "blank"
    if v == "photo_s4":
        return "unreadable"
    if row.get("noise"):
        return "noise"
    if row.get("degradation"):
        return "photo"
    return "print"


def _not_applicable_reason(row, param) -> str:
    if param == "pr_ms":
        return "no P waves" if row["signal"]["rhythm"] == "af" else "PR varies beat to beat"
    return "not defined for this rhythm"


def questions_for(row: dict, twin: dict | None) -> list[dict]:
    kind = _kind(row)
    truth, adj = row["truth"], row["adjudication"]
    out = []

    # --- abstention-only images -------------------------------------------------------
    if kind in ("blank", "unreadable"):
        reason = "blank grid: no trace" if kind == "blank" else "unreadable photo"
        for p, (tier, text, unit) in NUMERIC.items():
            out.append(_q(row, p, tier, text, unit, None, "number", abstain_expected=True,
                          abstention_reason=reason, verified_on="construction",
                          needs_audit=kind == "unreadable"))
        return out

    # --- T2-T4 numeric (+ T7 on traps) ---------------------------------------------------
    trap = row.get("machine_annotation") or {}
    for p, (tier, text, unit) in NUMERIC.items():
        own = adj[p]["status"]
        twin_ok = twin is not None and twin["adjudication"][p]["status"] == "agree"
        if truth.get(p) is None:
            if kind == "base":
                out.append(_q(row, p, tier, text, unit, None, "number", abstain_expected=True,
                              abstention_reason=_not_applicable_reason(row, p), verified_on="generator",
                              pixel_status=own))
            continue
        ans = round(truth[p], 1)
        extra = {"pixel_status": own}
        if trap.get("kind") == "trap" and trap.get("wrong_field") == p:
            tier = "T7"
            extra["trap"] = {"printed": trap["values"][p], "true": trap["true_value"]}
        if own == "agree":
            out.append(_q(row, p, tier, text, unit, ans, "number", **extra))
        elif kind in ("noise", "photo") and twin_ok:
            out.append(_q(row, p, tier, text, unit, ans, "number", verified_on="clean_twin", **extra))
        elif kind == "base" and adj[p].get("cause") == "ambiguous_boundary":
            out.append(_q(row, p, tier, text, unit, ans, "number", abstain_ok=True,
                          abstention_reason="ambiguous boundary", **extra))

    # --- T1 scale reading -------------------------------------------------------------
    if kind in ("base", "print") and adj.get("calibration", {}).get("status") == "agree":
        r = row["render"]
        for p, val in (("paper_speed_mm_s", r["speed_mm_s"]), ("gain_mm_mv", r["gain_mm_mv"])):
            tier, text, unit = SCALE[p]
            out.append(_q(row, p, tier, text, unit, float(val), "number", pixel_status="agree"))

    if kind != "base":
        return out

    # --- T5 counting ------------------------------------------------------------------
    vent = [b for b in row["beats"] if b["kind"] in ("normal", "pvc")]
    edge = any(COUNT_EDGE_S[0] <= b["anchor_s"] <= COUNT_EDGE_S[1] for b in vent)
    pix = row.get("pixel") or {}
    if not edge and pix:
        n_qrs = sum(0 <= b["anchor_s"] < STRIP_S for b in vent)
        n_pvc = sum(0 <= b["anchor_s"] < STRIP_S and b["kind"] == "pvc" for b in vent)
        for p, n, got in (("qrs_count", n_qrs, pix.get("n_qrs_all")), ("pvc_count", n_pvc, pix.get("n_pvc_all"))):
            tier, text, unit = COUNTS[p]
            if got == n:
                out.append(_q(row, p, tier, text, unit, int(n), "count", pixel_status="agree"))

    # --- T6 thresholds ----------------------------------------------------------------
    for key, (p, op, thr, text) in THRESHOLDS.items():
        v = truth.get(p)
        if v is None or adj[p]["status"] != "agree":
            continue
        margin = TOL["adjudication"][p]            # too close to the cut-off: skip
        if abs(v - thr) < margin:
            continue
        ans = {">": v > thr, ">=": v >= thr, "<": v < thr}[op]
        out.append(_q(row, key, "T6", text, "yes/no", bool(ans), "bool", prior_param=key,
                      pixel_status="agree", threshold={"param": p, "op": op, "value": thr}))
    return out


def build_questions(registry: list[dict]) -> list[dict]:
    by_id = {r["image_id"]: r for r in registry}
    qs = []
    for r in registry:
        qs += questions_for(r, by_id.get(r.get("twin_image_id")))
    return qs
