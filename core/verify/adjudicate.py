"""Per-parameter adjudication between mathematical and pixel truth."""
from __future__ import annotations

import yaml
from pathlib import Path

TOL = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "tolerances.yaml").read_text())
PARAMS = ["hr_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_f_ms"]


def adjudicate(math: dict, pixel: dict | None, pixel_error: str | None = None) -> dict:
    out = {}
    for k in PARAMS:
        if math.get(k) is None:  # not defined for this ECG (e.g. PR in AF)
            out[k] = {"status": "not_applicable"}
            continue
        if pixel is None:
            out[k] = {"status": "disagree", "cause": "digitisation", "detail": pixel_error}
            continue
        if pixel.get(k) is None:
            out[k] = {"status": "disagree", "cause": "digitisation", "detail": "pixel pipeline found no value"}
            continue
        diff = pixel[k] - math[k]
        tol = TOL["adjudication"][k]
        if abs(diff) <= tol:
            out[k] = {"status": "agree", "diff": round(diff, 2), "tol": tol}
        else:
            # Step 1 slice: clean images only, so the only causes we can
            # separate yet are digitisation vs ambiguous boundary.
            amb = k in ("qt_ms", "qtc_f_ms")
            out[k] = {"status": "disagree", "diff": round(diff, 2), "tol": tol,
                      "cause": "ambiguous_boundary" if amb else "digitisation"}
    return out
