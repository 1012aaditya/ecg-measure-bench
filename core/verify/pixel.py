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
Uses only the format templates (LAYOUTS, pulse/label conventions) from the renderer, never
its settings: grid scale, gain, speed, layout and row positions are measured from the image.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from core.render.paper import LAYOUTS, n_rows, LABEL_ZONE_MM, PULSE_MS, PULSE_GAP_MM, RHYTHM_LEAD, DURATION_S
from core.signal.model import LEADS, BOUNDARY_FRAC, MIN_AMP, VISIBLE

PIXEL_VERSION = "v3"  # v3: any grid colour/DPI, pulse-based layout + calibration, trace tracking
# v2: hump-based P/T windows, PVC exclusion, peak-based beats

SUSTAIN_S = 0.006
FS = 1000


# ---------- 1. grid and calibration ----------
def _major_spacing(profile: np.ndarray) -> float:
    """Spacing (px) of the major (5 mm) grid lines along one axis.

    Grid lines are found as peaks of the darkness profile; major lines are the darker
    cluster. A straight-line fit of their positions against their index gives the
    spacing with sub-pixel accuracy even when lines are snapped to whole pixels.
    """
    from scipy.signal import find_peaks
    pk, _ = find_peaks(profile, distance=2, prominence=0.10 * profile.max())
    if pk.size < 4:
        raise ValueError("grid lines not found")
    h = profile[pk]
    thr = (h.min() + h.max()) / 2
    for _ in range(20):                      # two-cluster split (1-D k-means)
        lo, hi = h[h <= thr], h[h > thr]
        if lo.size == 0 or hi.size == 0:
            break
        new = (lo.mean() + hi.mean()) / 2
        if abs(new - thr) < 1e-6:
            break
        thr = new
    major = pk[h > thr].astype(float)
    if major.size < 3:
        raise ValueError("major grid lines not found")
    # sub-pixel centre of each major line (3-point centroid)
    cen = []
    for x in major.astype(int):
        lo_, hi_ = max(x - 1, 0), min(x + 2, profile.size)
        w = profile[lo_:hi_]
        cen.append(float((np.arange(lo_, hi_) * w).sum() / w.sum()))
    cen = np.array(cen)
    d = np.diff(cen)
    med = np.median(d)
    step = float(np.mean(d[np.abs(d - med) < 0.3 * med]))   # integer-snapped lines: mean, not median
    for _ in range(3):                                       # refine the index assignment
        n = np.round((cen - cen[0]) / step)
        step = float(np.polyfit(n, cen, 1)[0])
    return step


def detect_grid(rgb: np.ndarray) -> float:
    """px per mm from the major grid lines. Colour-agnostic: the profile is the
    darkness of non-ink pixels, so red, green, blue and grey grids all work."""
    lum = rgb.astype(float).mean(-1)
    w = np.clip(250.0 - lum, 0, None)
    w[lum < INK_LUM] = 0
    ppm_x = _major_spacing(w.sum(0)) / 5.0
    ppm_y = _major_spacing(w.sum(1)) / 5.0
    return float((ppm_x + ppm_y) / 2)


INK_LUM = 130   # trace / text / pulse ink is darker than every grid colour's major lines
WEIGHT_LUM = 200.0  # centroid weight = darkness below this (minor grid lines ~220+ weigh 0)


def dark_mask(rgb):
    return rgb.astype(int).mean(-1) < INK_LUM


# Standard machine settings the reader snaps to (a human reading the printout does the same).
STD_SPEEDS = (25.0, 50.0)
STD_GAINS = (5.0, 10.0, 20.0)
LAYOUT_BY_ROWS = {n_rows(k): k for k in LAYOUTS}


def _snap(x, std, tol=0.10):
    best = min(std, key=lambda s: abs(x - s) / s)
    return best if abs(x - best) / best <= tol else x


def _runs(idx):
    """Split sorted indices into contiguous runs -> list of (start, end)."""
    if idx.size == 0:
        return []
    br = np.nonzero(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[br + 1]]
    ends = np.r_[idx[br], idx[-1]]
    return list(zip(starts, ends))


def detect_calibration(dark, ppm):
    """Find the calibration pulses in the left margin.

    Rising edge: the leftmost columns holding a vertical ink run >= 3 mm. Each run
    there is one row's pulse (count -> layout). Falling edge: the next such column
    group to the right at the same height. Height -> gain, width -> speed
    (snapped to standard values), pulse bottom -> row baseline.
    """
    H, W = dark.shape
    xmax = int(25 * ppm)
    min_run = int(3 * ppm)
    cols = {}
    for x in range(min(xmax, W)):
        rs = [(a, b) for a, b in _runs(np.flatnonzero(dark[:, x])) if b - a + 1 >= min_run]
        if rs:
            cols[x] = rs
    if not cols:
        raise ValueError("no calibration pulse found")
    xs = sorted(cols)
    # group adjacent columns into edges
    edges, cur = [], [xs[0]]
    for x in xs[1:]:
        if x - cur[-1] <= 1:
            cur.append(x)
        else:
            edges.append(cur)
            cur = [x]
    edges.append(cur)
    rise = edges[0]
    rows = []
    for a, b in cols[rise[len(rise) // 2]]:
        # falling edge: first later edge with a run overlapping this one
        fall = None
        for e in edges[1:]:
            if any(min(b, b2) - max(a, a2) > 0.5 * (b - a) for a2, b2 in cols[e[len(e) // 2]]):
                fall = e
                break
        if fall is None:
            continue
        thick = max(len(rise), 1)
        x_r, x_f = float(np.mean(rise)), float(np.mean(fall))
        rows.append({"top": a, "bottom": b, "x_rise": x_r, "x_fall": x_f, "thick": thick})
    if not rows:
        raise ValueError("calibration pulse has no falling edge")
    thick = float(np.median([r["thick"] for r in rows]))
    gains = [((r["bottom"] - r["top"] + 1) - thick) / ppm for r in rows]
    widths = [(r["x_fall"] - r["x_rise"]) / ppm for r in rows]
    gain_raw = float(np.median(gains))
    speed_raw = float(np.median(widths)) / (PULSE_MS / 1000)
    baselines = [r["bottom"] - (thick - 1) / 2 for r in rows]
    x0 = float(np.median([r["x_fall"] for r in rows])) + PULSE_GAP_MM * ppm
    n = len(rows)
    return {
        "gain": _snap(gain_raw, STD_GAINS), "speed": _snap(speed_raw, STD_SPEEDS),
        "gain_raw": gain_raw, "speed_raw": speed_raw,
        "n_rows": n, "layout": LAYOUT_BY_ROWS.get(n),
        "baselines_px": baselines, "x0_px": x0,
        "row_h_px": float(np.median(np.diff(baselines))) if n > 1 else None,
    }


# ---------- 2-4. extract and reconstruct ----------
def extract_trace(dark, ppm, cal, row, t0, t1, lum=None):
    """Follow one trace across [t0, t1) in a row band; returns (t, mV) at 1 kHz.

    Per column the ink runs inside the row band are found and the run closest to
    the previous column's trace position is kept, so a neighbouring lead that
    overlaps into this row is not averaged in. With `lum` (grey levels) the centre
    is the darkness-weighted centroid of that run +-2 px, which recovers the
    anti-aliased line's sub-pixel position (needed at 100-200 dpi).
    """
    gain, speed, x0 = cal["gain"], cal["speed"], cal["x0_px"]
    by = cal["baselines_px"][row]
    rh = cal["row_h_px"]
    y0 = int(max(by - 0.6 * rh, 0))
    y1 = int(min(by + 0.4 * rh, dark.shape[0]))
    x_start = x0 + (t0 * speed + LABEL_ZONE_MM) * ppm
    x_end = x0 + t1 * speed * ppm - 2
    xs = np.arange(int(np.ceil(x_start)), int(min(x_end, dark.shape[1])))
    if xs.size < 10:
        return None
    band = dark[y0:y1, xs]
    wband = None if lum is None else np.clip(WEIGHT_LUM - lum[y0:y1, xs], 0, None)
    yc = np.full(xs.size, np.nan)
    prev = by - y0
    for j in range(xs.size):
        rs = _runs(np.flatnonzero(band[:, j]))
        if not rs:
            continue
        a, b = min(rs, key=lambda r: 0 if r[0] <= prev <= r[1] else min(abs(r[0] - prev), abs(r[1] - prev)))
        if wband is None:
            yc[j] = (a + b) / 2
        else:
            lo_, hi_ = max(a - 2, 0), min(b + 3, band.shape[0])
            w = wband[lo_:hi_, j]
            yc[j] = float((np.arange(lo_, hi_) * w).sum() / w.sum())
        prev = yc[j]
    yc += y0
    ok = ~np.isnan(yc)
    if ok.sum() < 10:
        return None
    yc = np.interp(np.arange(yc.size), np.nonzero(ok)[0], yc[ok])
    t = (xs - x0) / ppm / speed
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
    # End 30 ms before QRS onset: the QRS foot (below its 10% threshold but up to
    # ~0.1 mV) must not count as a hump. The P peak is always >= 50 ms before onset.
    p1 = q["on_i"] - int(0.030 * FS)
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
    cal = detect_calibration(dark, ppm)
    if cal["layout"] is None:
        raise ValueError(f"unknown layout with {cal['n_rows']} rows")
    L = LAYOUTS[cal["layout"]]

    lum = rgb.astype(float).mean(-1)
    rt, rv = extract_trace(dark, ppm, cal, cal["n_rows"] - 1, 0.0, DURATION_S, lum)
    anchors = detect_anchors(rt, rv)
    is_pvc = classify_beats(rt, rv, anchors)
    vis = anchors[(anchors >= VISIBLE[0]) & (anchors <= VISIBLE[1])]
    rr = float(np.mean(np.diff(vis)))

    per_lead = {}
    for c, col in enumerate(L["cols"]):
        t0, t1 = c * L["panel_s"], (c + 1) * L["panel_s"]
        for r, lead in enumerate(col):
            tr = extract_trace(dark, ppm, cal, r, t0, t1, lum)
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
        "calibration": {"px_per_mm": ppm, "gain_mm_mv": cal["gain"], "speed_mm_s": cal["speed"],
                        "gain_raw": cal["gain_raw"], "speed_raw": cal["speed_raw"],
                        "layout": cal["layout"], "n_rows": cal["n_rows"]},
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
