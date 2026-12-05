"""Render a 12-lead ECG on standard paper: 3x4 layout plus a lead II rhythm strip.

LAYOUT is the published template of this format (positions in mm). The pixel
pipeline may use it, but must measure scale (px/mm), paper speed and gain
from the image itself.
"""
from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.signal.model import LEADS

RENDERER_VERSION = "v2"  # v2: images unchanged; metadata reports leads that leave their row

LAYOUT = {
    "margin_left_mm": 12.0,      # calibration pulse sits inside this margin
    "top_mm": 14.0,
    "row_h_mm": 32.0,
    "baseline_frac": 0.6,        # baseline position inside a row
    "label_zone_mm": 7.0,        # start of each panel holds the lead label
    "pulse_x_mm": 3.0,
    "pulse_ms": 200,
    "cols": [["I", "II", "III"], ["aVR", "aVL", "aVF"], ["V1", "V2", "V3"], ["V4", "V5", "V6"]],
    "rhythm_lead": "II",
    "panel_s": 2.5,
    "duration_s": 10.0,
}


def row_baseline_mm(r: int) -> float:
    return LAYOUT["top_mm"] + LAYOUT["row_h_mm"] * (r + LAYOUT["baseline_frac"])


def page_size_mm(speed: float):
    w = LAYOUT["margin_left_mm"] + LAYOUT["duration_s"] * speed + 6
    h = LAYOUT["top_mm"] + 4 * LAYOUT["row_h_mm"] + 4
    return w, h


def row_overlap(t, sig, gain) -> list:
    """Leads whose drawn trace leaves its own row band (enters the row above or below)."""
    idx = {l: i for i, l in enumerate(LEADS)}
    up = LAYOUT["row_h_mm"] * LAYOUT["baseline_frac"] / gain          # mV above baseline
    down = LAYOUT["row_h_mm"] * (1 - LAYOUT["baseline_frac"]) / gain  # mV below baseline
    out = []
    for c, col in enumerate(LAYOUT["cols"]):
        m = (t >= c * LAYOUT["panel_s"]) & (t < (c + 1) * LAYOUT["panel_s"])
        for lead in col:
            v = sig[idx[lead], m]
            if v.max() > up or v.min() < -down:
                out.append(lead)
    v = sig[idx[LAYOUT["rhythm_lead"]]]
    if v.max() > up or v.min() < -down:
        out.append("rhythm_" + LAYOUT["rhythm_lead"])
    return out


def render(t, sig, path, speed=25.0, gain=10.0, dpi=300, header=None, annotation=None):
    """Draw and save. Returns metadata about what was drawn."""
    idx = {l: i for i, l in enumerate(LEADS)}
    W, H = page_size_mm(speed)
    fig = plt.figure(figsize=(W / 25.4, H / 25.4), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    minor, major = (1.0, 0.82, 0.82), (0.93, 0.50, 0.50)
    for x in np.arange(0, W + 0.01, 1.0):
        is_major = abs(x / 5 - round(x / 5)) < 1e-6
        ax.axvline(x, color=major if is_major else minor, lw=0.55 if is_major else 0.3, zorder=0)
    for y in np.arange(0, H + 0.01, 1.0):
        is_major = abs(y / 5 - round(y / 5)) < 1e-6
        ax.axhline(y, color=major if is_major else minor, lw=0.55 if is_major else 0.3, zorder=0)

    ml = LAYOUT["margin_left_mm"]
    lw = 0.6
    pulse_w = LAYOUT["pulse_ms"] / 1000 * speed
    for r in range(4):
        b = row_baseline_mm(r)
        x0 = LAYOUT["pulse_x_mm"]
        ax.plot([x0 - 1.5, x0, x0, x0 + pulse_w, x0 + pulse_w, x0 + pulse_w + 1.5],
                [b, b, b - gain, b - gain, b, b], color="black", lw=lw, zorder=3)

    def x_of(tsec):
        return ml + tsec * speed

    for c, col in enumerate(LAYOUT["cols"]):
        t0, t1 = c * LAYOUT["panel_s"], (c + 1) * LAYOUT["panel_s"]
        m = (t >= t0) & (t < t1)
        for r, lead in enumerate(col):
            b = row_baseline_mm(r)
            ax.plot(x_of(t[m]), b - sig[idx[lead], m] * gain, color="black", lw=lw, zorder=3)
            ax.text(x_of(t0) + 1.0, b - 9, lead, fontsize=7, color="black", zorder=4)
    b = row_baseline_mm(3)
    ax.plot(x_of(t), b - sig[idx[LAYOUT["rhythm_lead"]]] * gain, color="black", lw=lw, zorder=3)
    ax.text(x_of(0) + 1.0, b - 9, LAYOUT["rhythm_lead"], fontsize=7, color="black", zorder=4)

    head = header or f"ID ECG-SYN   {speed:g} mm/s   {gain:g} mm/mV"
    ax.text(ml, 6, head, fontsize=7, color="black")
    if annotation:
        ax.text(ml + 90, 6, annotation, fontsize=7, color="black")

    overlap = row_overlap(t, sig, gain)
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)
    return {"speed_mm_s": speed, "gain_mm_mv": gain, "dpi": dpi, "layout": "3x4+II",
            "page_mm": [W, H], "annotation": annotation,
            "overlap_leads": overlap}
