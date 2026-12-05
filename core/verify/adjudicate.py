"""Per-parameter adjudication between mathematical and pixel truth.

Adjudication may look at what the renderer drew (settings, overlapping leads);
the pixel pipeline may not. Disagreements carry a cause:
  rendering           a lead left its row (overlap) on this image
  digitisation        the pixel pipeline misread the image (incl. calibration)
  ambiguous_boundary  QT/QTc boundary not resolvable at the 10% rule (feeds abstention)
"""
from __future__ import annotations

import yaml
from pathlib import Path

TOL = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "tolerances.yaml").read_text())
PARAMS = ["hr_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_f_ms"]


def check_calibration(pixel: dict | None, render_meta: dict | None) -> dict:
    """Did the pixel pipeline read the scale and layout the renderer used?"""
    if render_meta is None:
        return {"status": "not_checked"}
    if pixel is None:
        return {"status": "disagree", "detail": "no pixel result"}
    c = pixel.get("calibration", {})
    want = {"speed_mm_s": render_meta["speed_mm_s"], "gain_mm_mv": render_meta["gain_mm_mv"],
            "layout": render_meta["layout"]}
    got = {k: c.get(k) for k in want}
    return {"status": "agree" if got == want else "disagree", "read": got, "drawn": want}


def adjudicate(math: dict, pixel: dict | None, pixel_error: str | None = None,
               render_meta: dict | None = None, noise_meta: dict | None = None,
               degrade_meta: dict | None = None) -> dict:
    out = {}
    cal = check_calibration(pixel, render_meta)
    overlap = (render_meta or {}).get("overlap_leads") or []
    for k in PARAMS:
        if math.get(k) is None:  # not defined for this ECG (e.g. PR in AF)
            out[k] = {"status": "not_applicable"}
            continue
        if pixel is None:
            out[k] = {"status": "disagree", "cause": "digitisation", "detail": pixel_error}
            if degrade_meta:
                out[k]["detail"] = f"photo s{degrade_meta['severity']}: {pixel_error}"
            continue
        if cal["status"] == "disagree":
            out[k] = {"status": "disagree", "cause": "digitisation", "detail": "calibration misread"}
            continue
        if pixel.get(k) is None:
            out[k] = {"status": "disagree", "cause": "digitisation", "detail": "pixel pipeline found no value"}
            continue
        diff = pixel[k] - math[k]
        tol = TOL["adjudication"][k]
        if abs(diff) <= tol:
            out[k] = {"status": "agree", "diff": round(diff, 2), "tol": tol}
        else:
            if degrade_meta:
                cause, detail = "digitisation", f"photo degradation s{degrade_meta['severity']}"
            elif noise_meta and noise_meta.get("severity", 0) > 0:
                cause = "ambiguous_boundary"
                detail = f"signal noise: {noise_meta['type']} s{noise_meta['severity']}"
            elif overlap:
                cause, detail = "rendering", f"lead overlap: {', '.join(overlap)}"
            elif k in ("qt_ms", "qtc_f_ms"):
                cause, detail = "ambiguous_boundary", None
            else:
                cause, detail = "digitisation", None
            out[k] = {"status": "disagree", "diff": round(diff, 2), "tol": tol, "cause": cause}
            if detail:
                out[k]["detail"] = detail
    out["calibration"] = cal
    return out
