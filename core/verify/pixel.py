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

PIXEL_VERSION = "v2"  # v2: hump-based P/T windows, PVC exclusion, peak-based beats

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
def _scan(v, i, step, thr, lo, hi, sustain_s=SUSTAIN_S):
    """Move from i in direction step until |v| stays below thr for sustain_s."""
    n = int(sustain_s * FS)
    while lo <= i + step * n < hi:
        seg = v[i + step: i + step * (n + 1): step] if step > 0 else v[i - n:i][::-1]
        if np.all(np.abs(seg) < thr):
            return i
        i += step
    return None


def _humps(w, level, merge_s=0.030):
    """Contiguous regions of w >= level, merging gaps shorter than merge_s. -> [(i0, i1)]"""
    idx = np.nonzero(w >= level)[0]
    if idx.size == 0:
        return []
    out, a, b = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - b > merge_s * FS:
            out.append((a, b))
            a = i
        b = i
    out.append((a, b))
    return out


HUMP_FRAC = 0.25          # a hump is where |v| >= 25% of the window's max
# QRS boundaries bridge sub-threshold gaps inside the complex (initial q blip, R->S
# transition), matching the truth's envelope rule. The generator keeps >= 30 ms of
# ST segment, so the bridge cannot reach the T wave.
QRS_SUSTAIN_S = 0.016


def delineate_qrs(t, v, anchor):
    def idx(x):
        return int(round((x - t[0]) * FS))
    a0, a1 = idx(anchor - 0.12), idx(anchor + 0.12)
    if a0 < 0 or a1 >= v.size:
        return None
    w = np.abs(v[a0:a1])
    peak = w.max()
    if peak < MIN_AMP["QRS"]:
        return {"visible": False}
    ip = a0 + int(np.argmax(w))
    thr = BOUNDARY_FRAC * peak
    on = _scan(v, ip, -1, thr, 0, v.size, QRS_SUSTAIN_S)
    off = _scan(v, ip, +1, thr, 0, v.size, QRS_SUSTAIN_S)
    if on is None or off is None:
        return None
    return {"visible": True, "on_i": on, "off_i": off, "peak_mv": float(peak)}


def delineate_t(t, v, anchor, q, next_anchor):
    """T = first hump after the QRS offset, starting within a limit set by the RR."""
    def idx(x):
        return int(round((x - t[0]) * FS))
    s0 = q["off_i"] + int(0.02 * FS)
    rr = (next_anchor - anchor) if next_anchor is not None else 1.0
    end_t = anchor + 0.70 if next_anchor is None else min(anchor + 0.70, next_anchor - 0.10)
    s1 = min(idx(end_t), v.size - 1)
    if s1 - s0 < 20:
        return None
    w = np.abs(v[s0:s1])
    if w.max() < MIN_AMP["T"]:
        return None
    start_limit = min(0.25, 0.5 * rr - 0.05) * FS
    for h0, h1 in _humps(w, HUMP_FRAC * w.max()):
        if h0 > start_limit:
            break
        seg = w[h0:h1 + 1]
        pk = seg.max()
        if pk < MIN_AMP["T"]:
            continue
        ipt = s0 + h0 + int(np.argmax(seg))
        end = _scan(v, ipt, +1, BOUNDARY_FRAC * pk, 0, v.size)
        if end is None:
            return None
        return {"off_i": end, "peak_mv": float(pk)}
    return None


def delineate_p(t, v, q, lower_t):
    """P = last hump before the QRS onset, after lower_t (previous T end / PVC)."""
    def idx(x):
        return int(round((x - t[0]) * FS))
    p1 = q["on_i"] - int(0.015 * FS)
    p0 = max(q["on_i"] - int(0.42 * FS), idx(lower_t))
    if p0 <= 0 or p1 - p0 < int(0.08 * FS):
        return None
    w = np.abs(v[p0:p1])
    if w.max() < MIN_AMP["P"]:
        return None
    hs = _humps(w, HUMP_FRAC * w.max())
    h0, h1 = hs[-1]
    seg = w[h0:h1 + 1]
    pk = seg.max()
    if pk < MIN_AMP["P"]:
        return None
    ipp = p0 + h0 + int(np.argmax(seg))
    st = _scan(v, ipp, -1, BOUNDARY_FRAC * pk, 0, v.size)
    if st is None or st < p0:   # P must lie wholly inside its window
        return None
    return {"on_i": st, "peak_mv": float(pk)}


def delineate_lead(t, v, anchors, is_pvc):
    """Per-beat boundaries (relative to anchor) for normal beats inside this trace."""
    qs = {}
    for k, a in enumerate(anchors):
        if a - 0.12 < t[0] or a + 0.12 > t[-1]:
            continue
        qs[k] = delineate_qrs(t, v, a)
    tws = {}
    for k, q in qs.items():
        if not q or not q["visible"] or is_pvc[k]:
            continue
        if anchors[k] + 0.70 > t[-1] and (k + 1 >= len(anchors) or anchors[k + 1] > t[-1]):
            continue  # T may run past the panel edge
        nxt = anchors[k + 1] if k + 1 < len(anchors) else None
        tws[k] = delineate_t(t, v, anchors[k], q, nxt)
    out = []
    for k, q in qs.items():
        if q is None or is_pvc[k]:
            continue
        a = anchors[k]
        res = {"P": None, "QRS": None, "T": None}
        if not q["visible"]:
            out.append(res)
            continue
        res["QRS"] = {"on": t[q["on_i"]] - a, "off": t[q["off_i"]] - a, "peak_mv": q["peak_mv"]}
        tw = tws.get(k)
        if tw:
            res["T"] = {"off": t[tw["off_i"]] - a, "peak_mv": tw["peak_mv"]}
        # P search starts after the previous beat's T (or, failing that, 0.45 s after it).
        if k == 0 or a - 0.45 < t[0]:
            lower = None
        elif tws.get(k - 1):
            lower = t[tws[k - 1]["off_i"]] + 0.01
        else:
            lower = anchors[k - 1] + 0.45
        if lower is not None and lower > t[0]:
            pw = delineate_p(t, v, q, lower)
            if pw:
                res["P"] = {"on": t[pw["on_i"]] - a, "peak_mv": pw["peak_mv"]}
        out.append(res)
    return out


def detect_anchors(t, v):
    """R peaks on the rhythm strip: local maxima of |v| above 0.55 x the typical R height."""
    from scipy.signal import find_peaks
    a = np.abs(v)
    pk, prop = find_peaks(a, height=0.15, distance=int(0.25 * FS))
    if pk.size == 0:
        return np.array([])
    h = prop["peak_heights"]
    typical = np.median(h[h >= 0.6 * h.max()])   # R peaks only; T waves sit below 0.5 x R
    return t[pk[h >= 0.55 * typical]]   # generator guarantees T < 0.50 and QRS > 0.65 x typical


PVC_WIDTH = (1.3, 0.030)   # wider than 1.3x and 30 ms over the median strip QRS


def classify_beats(t, v, anchors):
    """Flag PVCs on the rhythm strip: much wider QRS than the median beat."""
    widths = []
    for a in anchors:
        q = delineate_qrs(t, v, a) if t[0] <= a - 0.12 and a + 0.12 <= t[-1] else None
        widths.append((q["off_i"] - q["on_i"]) / FS if q and q.get("visible") else np.nan)
    widths = np.array(widths)
    med = np.nanmedian(widths)
    return [bool(np.isfinite(w) and w > max(PVC_WIDTH[0] * med, med + PVC_WIDTH[1])) for w in widths]


# ---------- 6. measurements ----------
def measure(path: str) -> dict:
    rgb = np.asarray(Image.open(path).convert("RGB"))
    ppm = detect_grid(rgb)
    dark = dark_mask(rgb)
    gain, speed = detect_calibration(dark, ppm)

    rt, rv = extract_trace(dark, ppm, gain, speed, 3, 0.0, LAYOUT["duration_s"])
    anchors = detect_anchors(rt, rv)
    is_pvc = classify_beats(rt, rv, anchors)
    vis = anchors[(anchors >= VISIBLE[0]) & (anchors <= VISIBLE[1])]
    rr = float(np.mean(np.diff(vis)))

    per_lead = {}
    for c, col in enumerate(LAYOUT["cols"]):
        t0, t1 = c * LAYOUT["panel_s"], (c + 1) * LAYOUT["panel_s"]
        for r, lead in enumerate(col):
            tr = extract_trace(dark, ppm, gain, speed, r, t0, t1)
            beats = delineate_lead(*tr, anchors, is_pvc) if tr is not None else []
            per_lead[lead] = _median_beats(beats)

    def collect(g, key):
        return [per_lead[l][g][key] for l in LEADS if per_lead.get(l) and per_lead[l][g] and key in per_lead[l][g]]
    p_ons, q_ons = collect("P", "on"), collect("QRS", "on")
    q_offs, t_offs = collect("QRS", "off"), collect("T", "off")
    p_on = min(p_ons) if p_ons else None
    q_on, q_off, t_off = min(q_ons), max(q_offs), max(t_offs)
    qt = t_off - q_on
    return {
        "calibration": {"px_per_mm": ppm, "gain_mm_mv": gain, "speed_mm_s": speed},
        "hr_bpm": 60.0 / rr,
        "pr_ms": None if p_on is None else (q_on - p_on) * 1000,
        "qrs_ms": (q_off - q_on) * 1000,
        "qt_ms": qt * 1000,
        "qtc_f_ms": qt / rr ** (1 / 3) * 1000,
        "n_qrs_strip": int(vis.size),
        "n_pvc_strip": int(sum(p for a, p in zip(anchors, is_pvc) if VISIBLE[0] <= a <= VISIBLE[1])),
        "leads_used": {g: len(collect(g, k)) for g, k in (("P", "on"), ("QRS", "on"), ("T", "off"))},
    }


def _median_beats(beats):
    out = {}
    for g, keys in (("P", ["on"]), ("QRS", ["on", "off"]), ("T", ["off"])):
        vals = [b[g] for b in beats if b.get(g)]
        out[g] = {k: float(np.median([v[k] for v in vals])) for k in keys} if vals else None
    return out
