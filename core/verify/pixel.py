"""Pixel truth: re-measure an ECG from its rendered image only.

Steps (as specified in the design):
 1. Detect grid and calibration  -> px/mm (grid autocorrelation), gain and
    paper speed (calibration pulse height and width).
 2. Extract waveform pixels      -> dark trace mask, label zones excluded.
 3. Reconstruct the signal       -> column-wise trace centre -> mV vs s.
 4. Apply signal processing      -> baseline (isoelectric mode) removal, 1 kHz resample.
 5. Delineate boundaries         -> 10%-of-peak rule per wave group, per lead, per beat.
 6. Calculate measurements       -> HR, PR, QRS, QT, QTcF with the global conventions.
 7. Compare against references   -> done in adjudicate.py.
Uses only LAYOUT (the format's template) from the renderer, never its settings.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from core.render.paper import LAYOUT, row_baseline_mm
from core.signal.model import LEADS, BOUNDARY_FRAC, MIN_AMP, VISIBLE

PIXEL_VERSION = "v1"

SUSTAIN_S = 0.006
FS = 1000


# ---------- 1. grid and calibration ----------
def _period(profile: np.ndarray) -> float:
    p = profile - profile.mean()
    ac = np.correlate(p, p, "full")[p.size - 1:]
    lo, hi = 10, min(400, p.size // 4)
    L = lo + int(np.argmax(ac[lo:hi]))            # strongest: 5 mm major lines
    peaks = []
    for n in range(1, 30):
        c = int(round(n * L))
        if c + 3 >= ac.size:
            break
        w = ac[c - 3:c + 4]
        k = c - 3 + int(np.argmax(w))
        if 1 <= k < ac.size - 1:
            y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
            d = (y0 - y2) / (2 * (y0 - 2 * y1 + y2)) if (y0 - 2 * y1 + y2) != 0 else 0
            peaks.append((n, k + d))
    n, x = np.array(peaks).T
    slope = np.polyfit(n, x, 1)[0]
    return slope / 5.0                              # px per mm


def detect_grid(rgb: np.ndarray) -> float:
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    grid = (r > 180) & (r - g > 20) & (r - b > 20)
    ppm_x = _period(grid.sum(0).astype(float))
    ppm_y = _period(grid.sum(1).astype(float))
    return float((ppm_x + ppm_y) / 2)


def dark_mask(rgb):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return (r < 110) & (g < 110) & (b < 110)


def detect_calibration(dark, ppm):
    """Pulse height -> gain (mm/mV); pulse width -> paper speed (mm/s)."""
    gains, widths = [], []
    for r in range(4):
        by = row_baseline_mm(r) * ppm
        y0, y1 = int(by - 25 * ppm), int(by + 3 * ppm)
        x1 = int((LAYOUT["margin_left_mm"] - 0.5) * ppm)
        sub = dark[max(y0, 0):y1, 0:x1]
        ys, xs = np.nonzero(sub)
        if ys.size == 0:
            continue
        top = ys.min()
        plat_cols = np.unique(xs[ys <= top + 1])
        xm = int(np.median(plat_cols))
        col = sub[:, xm]
        run = 0
        while top + run < col.size and col[top + run]:
            run += 1
        thick = max(run, 1)
        top_c = top + (thick - 1) / 2
        lead_in = ys[xs < plat_cols.min() - 2 * thick]
        if lead_in.size == 0:
            continue
        base_c = float(np.median(lead_in))
        gains.append((base_c - top_c) / ppm)     # mm for 1 mV
        extent = plat_cols.max() - plat_cols.min() + 1
        widths.append((extent - thick) / ppm)
    gain = float(np.median(gains))
    speed = float(np.median(widths)) / (LAYOUT["pulse_ms"] / 1000)
    return gain, speed


# ---------- 2-4. extract and reconstruct ----------
def extract_trace(dark, ppm, gain, speed, row, t0, t1):
    by = row_baseline_mm(row) * ppm
    half = LAYOUT["row_h_mm"] / 2 * ppm
    y0, y1 = int(by - 1.2 * half), int(by + 0.8 * half)
    x_start = (LAYOUT["margin_left_mm"] + t0 * speed + LAYOUT["label_zone_mm"]) * ppm
    x_end = (LAYOUT["margin_left_mm"] + t1 * speed) * ppm - 2
    xs = np.arange(int(np.ceil(x_start)), int(x_end))
    band = dark[y0:y1, xs]
    ys = np.arange(y0, y1)[:, None]
    cnt = band.sum(0)
    yc = np.where(cnt > 0, (band * ys).sum(0) / np.maximum(cnt, 1), np.nan)
    ok = ~np.isnan(yc)
    if ok.sum() < 10:
        return None
    yc = np.interp(np.arange(yc.size), np.nonzero(ok)[0], yc[ok])
    t = (xs / ppm - LAYOUT["margin_left_mm"]) / speed
    v = (by - yc) / ppm / gain
    # isoelectric baseline = mode of the trace
    hist, edges = np.histogram(v, bins=np.arange(v.min(), v.max() + 0.004, 0.002))
    base = edges[np.argmax(hist)] + 0.001
    v = v - base
    tu = np.arange(t[0], t[-1], 1 / FS)
    return tu, np.interp(tu, t, v)


# ---------- 5. delineation ----------
def _scan(v, i, step, thr, lo, hi):
    """Move from i in direction step until |v| stays below thr for SUSTAIN_S."""
    n = int(SUSTAIN_S * FS)
    while lo <= i + step * n < hi:
        seg = v[i + step: i + step * (n + 1): step] if step > 0 else v[i - n:i][::-1]
        if np.all(np.abs(seg) < thr):
            return i
        i += step
    return None


def delineate_beat(t, v, anchor, next_anchor):
    """Boundaries relative to anchor for one beat in one lead (None if not visible)."""
    def idx(x):
        return int(round((x - t[0]) * FS))
    res = {"P": None, "QRS": None, "T": None}
    a0, a1 = idx(anchor - 0.12), idx(anchor + 0.12)
    if a0 < 0 or a1 >= v.size:
        return None
    w = np.abs(v[a0:a1])
    peak = w.max()
    if peak < MIN_AMP["QRS"]:
        return res
    ip = a0 + int(np.argmax(w))
    thr = BOUNDARY_FRAC * peak
    on = _scan(v, ip, -1, thr, 0, v.size)
    off = _scan(v, ip, +1, thr, 0, v.size)
    if on is None or off is None:
        return None
    res["QRS"] = {"on": t[on] - anchor, "off": t[off] - anchor, "peak_mv": float(peak)}
    # T wave
    s0 = off + int(0.06 * FS)
    s1 = min(idx(anchor + 0.65), idx(next_anchor - 0.30) if next_anchor else v.size, v.size - 1)
    if s1 - s0 > 20:
        w = np.abs(v[s0:s1])
        pk = w.max()
        if pk >= MIN_AMP["T"]:
            ipt = s0 + int(np.argmax(w))
            end = _scan(v, ipt, +1, BOUNDARY_FRAC * pk, 0, v.size)
            if end is not None:
                res["T"] = {"off": t[end] - anchor, "peak_mv": float(pk)}
    # P wave
    p0, p1 = max(on - int(0.22 * FS), 0), on - int(0.005 * FS)
    if p0 > 0 and p1 - p0 > 20:
        w = np.abs(v[p0:p1])
        pk = w.max()
        if pk >= MIN_AMP["P"]:
            ipp = p0 + int(np.argmax(w))
            st = _scan(v, ipp, -1, BOUNDARY_FRAC * pk, 0, v.size)
            if st is not None:
                res["P"] = {"on": t[st] - anchor, "peak_mv": float(pk)}
    return res


def detect_anchors(t, v):
    a = np.abs(v)
    thr = 0.5 * a.max()
    out, i = [], 0
    refractory = int(0.3 * FS)
    while i < a.size:
        if a[i] >= thr:
            j = min(i + int(0.1 * FS), a.size)
            k = i + int(np.argmax(a[i:j]))
            out.append(t[k])
            i = k + refractory
        else:
            i += 1
    return np.array(out)


# ---------- 6. measurements ----------
def measure(path: str) -> dict:
    rgb = np.asarray(Image.open(path).convert("RGB"))
    ppm = detect_grid(rgb)
    dark = dark_mask(rgb)
    gain, speed = detect_calibration(dark, ppm)

    rt, rv = extract_trace(dark, ppm, gain, speed, 3, 0.0, LAYOUT["duration_s"])
    anchors = detect_anchors(rt, rv)
    vis = anchors[(anchors >= VISIBLE[0]) & (anchors <= VISIBLE[1])]
    rr = float(np.mean(np.diff(vis)))

    per_lead = {}
    for c, col in enumerate(LAYOUT["cols"]):
        t0, t1 = c * LAYOUT["panel_s"], (c + 1) * LAYOUT["panel_s"]
        for r, lead in enumerate(col):
            tr = extract_trace(dark, ppm, gain, speed, r, t0, t1)
            beats = []
            if tr is not None:
                t, v = tr
                for k, a in enumerate(anchors):
                    if a - 0.45 < t[0] or a + 0.65 > t[-1]:
                        continue
                    nxt = anchors[k + 1] if k + 1 < len(anchors) else None
                    d = delineate_beat(t, v, a, nxt)
                    if d is not None:
                        beats.append(d)
            per_lead[lead] = _median_beats(beats)

    def collect(g, key):
        return [per_lead[l][g][key] for l in LEADS if per_lead.get(l) and per_lead[l][g] and key in per_lead[l][g]]
    p_on, q_on = min(collect("P", "on")), min(collect("QRS", "on"))
    q_off, t_off = max(collect("QRS", "off")), max(collect("T", "off"))
    qt = t_off - q_on
    return {
        "calibration": {"px_per_mm": ppm, "gain_mm_mv": gain, "speed_mm_s": speed},
        "hr_bpm": 60.0 / rr,
        "pr_ms": (q_on - p_on) * 1000,
        "qrs_ms": (q_off - q_on) * 1000,
        "qt_ms": qt * 1000,
        "qtc_f_ms": qt / rr ** (1 / 3) * 1000,
        "n_qrs_strip": int(vis.size),
        "leads_used": {g: len(collect(g, k)) for g, k in (("P", "on"), ("QRS", "on"), ("T", "off"))},
    }


def _median_beats(beats):
    out = {}
    for g, keys in (("P", ["on"]), ("QRS", ["on", "off"]), ("T", ["off"])):
        vals = [b[g] for b in beats if b.get(g)]
        out[g] = {k: float(np.median([v[k] for v in vals])) for k in keys} if vals else None
    return out
