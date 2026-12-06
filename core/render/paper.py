"""Render a 12-lead ECG on standard paper.

Layouts: "3x4+II" (four 2.5 s columns of three leads, plus a 10 s lead II rhythm
strip) and "6x2+II" (two 5 s columns of six leads, plus the rhythm strip).
Knobs: paper speed (25/50 mm/s), gain (5/10/20 mm/mV), DPI, grid colour, and an
optional printed machine annotation (a measurement line, correct or a trap).

LAYOUTS is the published template of each format (positions in mm). The pixel
pipeline may use it, but must measure scale (px/mm), paper speed, gain and the
row positions from the image itself. Every row starts with a 1 mV, 200 ms
calibration pulse; the trace starts PULSE_GAP_MM after the pulse ends.
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.signal.model import LEADS

# v3: layouts 3x4+II / 6x2+II, speed/gain/dpi/grid knobs, printed annotations.
# v3.1: traces=False draws a blank grid (abstention control); other images unchanged.
# Base settings (25 mm/s, 10 mm/mV, 300 dpi, 3x4+II, red grid) draw the same image as v1/v2.
RENDERER_VERSION = "v3.1"

PULSE_X_MM = 3.0
PULSE_MS = 200
PULSE_GAP_MM = 4.0        # trace t=0 starts this far right of the pulse's falling edge
LABEL_ZONE_MM = 7.0       # start of each panel holds the lead label
TOP_MM = 14.0             # header band (patient line, machine annotation)
DURATION_S = 10.0
RHYTHM_LEAD = "II"

LAYOUTS = {
    "3x4+II": {
        "cols": [["I", "II", "III"], ["aVR", "aVL", "aVF"], ["V1", "V2", "V3"], ["V4", "V5", "V6"]],
        "row_h_mm": 32.0, "baseline_frac": 0.6, "panel_s": 2.5,
    },
    "6x2+II": {
        "cols": [["I", "II", "III", "aVR", "aVL", "aVF"], ["V1", "V2", "V3", "V4", "V5", "V6"]],
        "row_h_mm": 25.0, "baseline_frac": 0.6, "panel_s": 5.0,
    },
}
# Backwards-compatible view of the default format.
LAYOUT = {
    "margin_left_mm": 12.0, "top_mm": TOP_MM, "label_zone_mm": LABEL_ZONE_MM,
    "pulse_x_mm": PULSE_X_MM, "pulse_ms": PULSE_MS, "rhythm_lead": RHYTHM_LEAD,
    "duration_s": DURATION_S, **LAYOUTS["3x4+II"],
}

# (minor, major) line colours as RGB 0-1.
GRIDS = {
    "red": ((1.0, 0.82, 0.82), (0.93, 0.50, 0.50)),
    "green": ((0.82, 0.95, 0.82), (0.45, 0.78, 0.45)),
    "blue": ((0.84, 0.89, 1.0), (0.50, 0.62, 0.92)),
    "gray": ((0.86, 0.86, 0.86), (0.62, 0.62, 0.62)),
}

BASE_SETTINGS = {"speed": 25.0, "gain": 10.0, "dpi": 300, "layout": "3x4+II", "grid": "red", "annotation": None}


def n_rows(layout: str) -> int:
    return len(LAYOUTS[layout]["cols"][0]) + 1


def margin_left_mm(speed: float) -> float:
    return PULSE_X_MM + PULSE_MS / 1000 * speed + PULSE_GAP_MM


def row_baseline_mm(r: int, layout: str = "3x4+II") -> float:
    L = LAYOUTS[layout]
    return TOP_MM + L["row_h_mm"] * (r + L["baseline_frac"])


def page_size_mm(speed: float, layout: str = "3x4+II"):
    w = margin_left_mm(speed) + DURATION_S * speed + 6
    h = TOP_MM + n_rows(layout) * LAYOUTS[layout]["row_h_mm"] + 4
    return w, h


def row_overlap(t, sig, gain, layout: str = "3x4+II") -> list:
    """Leads whose drawn trace leaves its own row band (enters the row above or below)."""
    L = LAYOUTS[layout]
    idx = {l: i for i, l in enumerate(LEADS)}
    up = L["row_h_mm"] * L["baseline_frac"] / gain          # mV above baseline
    down = L["row_h_mm"] * (1 - L["baseline_frac"]) / gain  # mV below baseline
    out = []
    for c, col in enumerate(L["cols"]):
        m = (t >= c * L["panel_s"]) & (t < (c + 1) * L["panel_s"])
        for lead in col:
            v = sig[idx[lead], m]
            if v.max() > up or v.min() < -down:
                out.append(lead)
    v = sig[idx[RHYTHM_LEAD]]
    if v.max() > up or v.min() < -down:
        out.append("rhythm_" + RHYTHM_LEAD)
    return out


def annotation_text(values: dict) -> str:
    """Machine measurement line, e.g. 'HR 72 bpm  PR 160 ms  QRS 92 ms  QT/QTc 380/410 ms'."""
    f = lambda k: "---" if values.get(k) is None else f"{values[k]:.0f}"
    return (f"HR {f('hr_bpm')} bpm   PR {f('pr_ms')} ms   QRS {f('qrs_ms')} ms   "
            f"QT/QTcF {f('qt_ms')}/{f('qtc_f_ms')} ms")


def render(t, sig, path, speed=25.0, gain=10.0, dpi=300, layout="3x4+II", grid="red",
           header=None, annotation=None, traces=True):
    """Draw and save. Returns metadata about what was drawn."""
    L = LAYOUTS[layout]
    idx = {l: i for i, l in enumerate(LEADS)}
    W, H = page_size_mm(speed, layout)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    minor, major = GRIDS[grid]
    for x in np.arange(0, W + 0.01, 1.0):
        is_major = abs(x / 5 - round(x / 5)) < 1e-6
        ax.axvline(x, color=major if is_major else minor, lw=0.55 if is_major else 0.3, zorder=0)
    for y in np.arange(0, H + 0.01, 1.0):
        is_major = abs(y / 5 - round(y / 5)) < 1e-6
        ax.axhline(y, color=major if is_major else minor, lw=0.55 if is_major else 0.3, zorder=0)

    ml = margin_left_mm(speed)
    lw = 0.6
    pulse_w = PULSE_MS / 1000 * speed
    for r in range(n_rows(layout)):
        b = row_baseline_mm(r, layout)
        x0 = PULSE_X_MM
        ax.plot([x0 - 1.5, x0, x0, x0 + pulse_w, x0 + pulse_w, x0 + pulse_w + 1.5],
                [b, b, b - gain, b - gain, b, b], color="black", lw=lw, zorder=3)

    def x_of(tsec):
        return ml + tsec * speed

    for c, col in enumerate(L["cols"]):
        t0, t1 = c * L["panel_s"], (c + 1) * L["panel_s"]
        m = (t >= t0) & (t < t1)
        for r, lead in enumerate(col):
            b = row_baseline_mm(r, layout)
            if traces:
                ax.plot(x_of(t[m]), b - sig[idx[lead], m] * gain, color="black", lw=lw, zorder=3)
            ax.text(x_of(t0) + 1.0, b - 9, lead, fontsize=7, color="black", zorder=4)
    b = row_baseline_mm(n_rows(layout) - 1, layout)
    if traces:
        ax.plot(x_of(t), b - sig[idx[RHYTHM_LEAD]] * gain, color="black", lw=lw, zorder=3)
    ax.text(x_of(0) + 1.0, b - 9, RHYTHM_LEAD, fontsize=7, color="black", zorder=4)

    head = header or f"ID ECG-SYN   {speed:g} mm/s   {gain:g} mm/mV"
    ax.text(ml, 6, head, fontsize=7, color="black")
    if annotation:
        ax.text(ml + 90, 6, annotation, fontsize=7, color="black")

    overlap = row_overlap(t, sig, gain, layout) if traces else []
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return {"speed_mm_s": speed, "gain_mm_mv": gain, "dpi": dpi, "layout": layout, "grid": grid,
            "page_mm": [W, H], "annotation": annotation, "overlap_leads": overlap, "traces": traces}
