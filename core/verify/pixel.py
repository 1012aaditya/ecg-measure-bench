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

PIXEL_VERSION = "v5.2"  # v5.2: T window 0.80 s / start 0.35 s for long QT  # v5.1: adds n_qrs_all / n_pvc_all; measurements unchanged
# v5  # v5: illumination flattening; optional rectification of degraded photos
# v4: noise conditioning (mains notch, adaptive low-pass, isoelectric baseline)
# v3: any grid colour/DPI, pulse-based layout + calibration, trace tracking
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
        if w.sum() > 0:
            cen.append(float((np.arange(lo_, hi_) * w).sum() / w.sum()))
    cen = np.array(cen)
    if cen.size < 3 or not np.all(np.isfinite(cen)):
        raise ValueError("major grid lines not found")
    d = np.diff(cen)
    med = np.median(d)
    good = d[np.abs(d - med) < 0.3 * med]
    if med <= 0 or good.size == 0:
        raise ValueError("major grid lines not found")
    step = float(np.mean(good))   # integer-snapped lines: mean, not median
    for _ in range(3):                                       # refine the index assignment
        n = np.round((cen - cen[0]) / step)
        step = float(np.polyfit(n, cen, 1)[0])
    return step


def detect_grid(rgb: np.ndarray, dark: np.ndarray | None = None) -> float:
    """px per mm from the major grid lines. Colour-agnostic: the profile is the
    darkness of non-ink pixels, so red, green, blue and grey grids all work.
    Raises if the x and y scales disagree (> 2%): an unreadable grid."""
    lum = rgb.astype(float).mean(-1)
    w = np.clip(250.0 - lum, 0, None)
    w[dark_mask(rgb) if dark is None else dark] = 0
    ppm_x = _major_spacing(w.sum(0)) / 5.0
    ppm_y = _major_spacing(w.sum(1)) / 5.0
    if abs(ppm_x / ppm_y - 1) > 0.02:
        raise ValueError(f"grid scales disagree: x {ppm_x:.3f} y {ppm_y:.3f} px/mm")
    return float((ppm_x + ppm_y) / 2)


INK_LUM = 130   # trace / text / pulse ink is darker than every grid colour's major lines
WEIGHT_LUM = 200.0  # centroid weight = darkness below this (minor grid lines ~220+ weigh 0)


def ink_levels(rgb) -> tuple[float, float]:
    """(ink, paper) levels of the brightest channel: ink is achromatic and dark in every
    channel, a coloured grid is bright in at least one. Clean printouts give (0, 255)."""
    v = rgb.max(-1)
    return float(np.percentile(v, 0.1)), float(np.median(v))


def thresholds(rgb) -> tuple[float, float]:
    """(ink threshold, centroid-weight threshold) on the brightest channel, scaled between
    the image's own ink and paper levels; clean printouts give exactly (130, 200)."""
    ink, paper = ink_levels(rgb)
    span = max(paper - ink, 1.0)
    return ink + (INK_LUM / 255) * span, ink + (WEIGHT_LUM / 255) * span


def dark_mask(rgb, thr: float | None = None):
    if thr is None:
        thr = thresholds(rgb)[0]
    return rgb.max(-1) < thr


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
def extract_trace(dark, ppm, cal, row, t0, t1, lum=None, wthr=None):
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
    wband = None if lum is None else np.clip((WEIGHT_LUM if wthr is None else wthr) - lum[y0:y1, xs], 0, None)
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


# ---------- 4b. signal conditioning (noise, Step 2d) ----------
MAINS_HZ = (50.0, 60.0)
MAINS_MIN_MV, MAINS_RATIO = 0.004, 5.0
HF_NOISE_MV = 0.001      # column-rate HF estimate above this -> 40 Hz low-pass (clean ~0.0002)
LOWPASS_HZ = 40.0
ISO_WIN_S = 0.040        # length of an isoelectric window
WANDER_MV = 0.05         # isoelectric points spread more than this -> wander removal
WANDER_HP_HZ = 0.5
QRS_GUARD_S = 0.035      # isoelectric windows end this long before the next R (keeps the PR segment)


def mains_hz(v):
    """Mains frequency if a narrow spectral peak at 50 or 60 Hz stands out, else None.
    (A notch on a clean trace rings after every QRS, so it is applied only when needed.)"""
    if v.size < 512:
        return None
    x = (v - v.mean()) * np.hanning(v.size)
    spec = np.abs(np.fft.rfft(x)) * 2 / np.hanning(v.size).sum()
    f = np.fft.rfftfreq(v.size, 1 / FS)
    best = None
    for f0 in MAINS_HZ:
        pk = spec[np.abs(f - f0) <= 0.5].max()
        ref = np.median(spec[(np.abs(f - f0) > 2) & (np.abs(f - f0) <= 8)])
        if pk > MAINS_MIN_MV and pk > MAINS_RATIO * ref and (best is None or pk > best[1]):
            best = (f0, pk)
    return None if best is None else best[0]


def _notch(v, f0=None):
    from scipy.signal import iirnotch, filtfilt
    f0 = mains_hz(v) if f0 is None else f0
    if f0 is None:
        return v
    b, a = iirnotch(f0, 30.0, FS)
    return filtfilt(b, a, v) if v.size > 3 * max(len(a), len(b)) else v


def hf_noise(v, step=1):
    """Robust high-frequency noise estimate: MAD of the 2nd difference, scaled. Computed at
    the image's column spacing (`step` samples at 1 kHz), where the noise still lives."""
    d2 = np.diff(v[::max(int(step), 1)], 2)
    return float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6))


def _lowpass(v):
    from scipy.signal import butter, sosfiltfilt
    sos = butter(2, LOWPASS_HZ, fs=FS, output="sos")
    return sosfiltfilt(sos, v) if v.size > 30 else v


def _flattest(t, v, a, b):
    """(centre time, mean) of the lowest-variance ISO_WIN_S window in [a, b]. Plain variance,
    not residual of a line fit: a straight T-wave flank must not count as flat."""
    i0, i1 = np.searchsorted(t, a), np.searchsorted(t, b)
    n = int(ISO_WIN_S * FS)
    if i1 - i0 < n + 2:
        return None
    c1 = np.cumsum(np.r_[0.0, v[i0:i1]])
    c2 = np.cumsum(np.r_[0.0, v[i0:i1] ** 2])
    m = (c1[n:] - c1[:-n]) / n
    var = (c2[n:] - c2[:-n]) / n - m ** 2
    j = int(np.argmin(var))
    return float(t[i0 + j + n // 2]), float(m[j])


def isoelectric_points(t, v, anchors):
    """(time, level) of the flattest window of every R-R interval (TP or PR segment; from
    60% of the RR to QRS_GUARD_S before the next R). Uses every beat, including ones just
    outside this trace, so a window never sits on a neighbouring beat's T wave. Levels are
    median-of-3 smoothed so a window that landed on a wave does not count as drift."""
    a = np.sort(np.asarray(anchors, float))
    if a.size < 2:
        return []
    rr = float(np.median(np.diff(a)))
    bounds = [(a[k] + 0.6 * (a[k + 1] - a[k]), a[k + 1] - QRS_GUARD_S) for k in range(a.size - 1)]
    bounds.append((a[-1] + 0.6 * rr, a[-1] + rr - QRS_GUARD_S))
    pts = []
    for lo, hi in bounds:
        lo, hi = max(lo, t[0]), min(hi, t[-1])
        if hi - lo > ISO_WIN_S:
            p = _flattest(t, v, lo, hi)
            if p is not None:
                pts.append(p)
    pts.sort()
    if len(pts) >= 3:
        y = [p[1] for p in pts]
        sm = [y[0]] + [float(np.median(y[i - 1:i + 2])) for i in range(1, len(y) - 1)] + [y[-1]]
        pts = [(p[0], z) for p, z in zip(pts, sm)]
    return pts


def has_wander(t, v, anchors) -> bool:
    """Decided once, on the 10 s rhythm strip: do the isoelectric levels drift?"""
    pts = isoelectric_points(t, v, anchors)
    return len(pts) >= 3 and float(np.ptp([p[1] for p in pts])) > WANDER_MV


def isoelectric_baseline(t, v, anchors):
    """Shape-preserving spline through the isoelectric points (removes wander and drift
    without touching the waves)."""
    from scipy.interpolate import PchipInterpolator
    pts = isoelectric_points(t, v, anchors)
    if not pts:
        return np.zeros_like(v)
    if len(pts) == 1:
        return np.full_like(v, pts[0][1])
    x, y = np.array(pts).T
    keep = np.r_[True, np.diff(x) > 1e-3]
    x, y = x[keep], y[keep]
    if x.size == 1:
        return np.full_like(v, y[0])
    base = PchipInterpolator(x, y, extrapolate=False)(t)
    base[t < x[0]] = y[0]
    base[t > x[-1]] = y[-1]
    return base


def condition(t, v, anchors, wander: bool, step: int = 1):
    """Mains notch; 40 Hz low-pass if high-frequency noise is present; isoelectric spline
    baseline if the strip showed wander (otherwise the trace-mode baseline is kept)."""
    v = _notch(v)
    noisy = hf_noise(v, step) > HF_NOISE_MV
    if noisy:
        v = _lowpass(v)
    if wander:
        # Zero-phase 0.5 Hz high-pass (AHA-style), then re-level on the isoelectric points.
        # Beat-knot splines leave larger errors at slow rates (knots 1-1.5 s apart).
        from scipy.signal import butter, sosfiltfilt
        if v.size > 50:
            v = sosfiltfilt(butter(2, WANDER_HP_HZ, btype="high", fs=FS, output="sos"), v)
        pts = isoelectric_points(t, v, anchors)
        if pts:
            v = v - float(np.median([p[1] for p in pts]))
    return v, noisy


def detection_signal(v):
    """Narrow deflections only (QRS): subtract a 250 ms running median (removes P, T,
    baseline wander and slow electrode-motion bumps)."""
    from scipy.ndimage import median_filter
    v = _notch(v)
    return v - median_filter(v, size=int(0.25 * FS), mode="nearest")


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
T_WINDOW_S = 0.80         # T search ends this long after the R (long QT at slow rates)
T_START_MAX_S = 0.35      # T hump must start within this of the QRS offset (and < half the RR)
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
    end_t = anchor + T_WINDOW_S if next_anchor is None else min(anchor + T_WINDOW_S, next_anchor - 0.10)
    s1 = min(idx(end_t), v.size - 1)
    if s1 - s0 < 20:
        return None
    w = np.abs(v[s0:s1])
    if w.max() < MIN_AMP["T"]:
        return None
    start_limit = min(T_START_MAX_S, 0.5 * rr - 0.05) * FS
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
        if anchors[k] + T_WINDOW_S > t[-1] and (k + 1 >= len(anchors) or anchors[k + 1] > t[-1]):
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
def flatten_illumination(rgb: np.ndarray) -> np.ndarray:
    """Divide out uneven lighting (shadows, gradients): the paper background is estimated
    by a large grey dilation (which erases thin ink and grid lines) and scaled to white.
    On an evenly lit printout the background is already white and nothing changes."""
    import cv2
    lum = rgb.astype(np.float32).mean(-1)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    bg = cv2.dilate(lum, k)
    bg = cv2.GaussianBlur(bg, (0, 0), 15)
    if bg.min() >= 250:
        return rgb
    gain = 255.0 / np.clip(bg, 30, 255)
    return np.clip(rgb.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


def load_image(path: str, rectify: dict | None = None) -> np.ndarray:
    """RGB image; with `rectify` (homography + clean_size from the degrader's metadata),
    the stored geometry is undone first (known-geometry verification of photos)."""
    rgb = np.asarray(Image.open(path).convert("RGB"))
    if rectify is not None:
        from core.render.degrade import rectify as _rect
        rgb = _rect(rgb, rectify["homography"], rectify["clean_size"])
    return flatten_illumination(rgb)


def measure(path: str, rectify: dict | None = None) -> dict:
    rgb = load_image(path, rectify)
    ink_thr, w_thr = thresholds(rgb)
    dark = dark_mask(rgb, ink_thr)
    ppm = detect_grid(rgb, dark)
    cal = detect_calibration(dark, ppm)
    if cal["layout"] is None:
        raise ValueError(f"unknown layout with {cal['n_rows']} rows")
    L = LAYOUTS[cal["layout"]]

    lum = rgb.max(-1).astype(float)   # brightest channel: ink dark, coloured grid bright
    rt, rv = extract_trace(dark, ppm, cal, cal["n_rows"] - 1, 0.0, DURATION_S, lum, w_thr)
    anchors = detect_anchors(rt, detection_signal(rv))
    wander = has_wander(rt, _notch(rv), anchors)
    step = max(1, int(round(FS / (ppm * cal["speed"]))))   # 1 kHz samples per image column
    rv, strip_noisy = condition(rt, rv, anchors, wander, step)
    is_pvc = classify_beats(rt, rv, anchors)
    vis = anchors[(anchors >= VISIBLE[0]) & (anchors <= VISIBLE[1])]
    rr = float(np.mean(np.diff(vis)))

    per_lead = {}
    n_lowpassed = int(strip_noisy)
    for c, col in enumerate(L["cols"]):
        t0, t1 = c * L["panel_s"], (c + 1) * L["panel_s"]
        for r, lead in enumerate(col):
            tr = extract_trace(dark, ppm, cal, r, t0, t1, lum, w_thr)
            if tr is not None:
                tv, vv = tr
                vv, noisy = condition(tv, vv, anchors, wander, step)
                n_lowpassed += noisy
                beats = delineate_lead(tv, vv, anchors, is_pvc)
            else:
                beats = []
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
        "n_qrs_all": int(len(anchors)),          # every QRS found on the 10 s strip
        "n_pvc_all": int(sum(is_pvc)),
        "leads_used": {g: len(collect(g, k)) for g, k in (("P", "on"), ("QRS", "on"), ("T", "off"))},
        "traces_lowpassed": n_lowpassed,
        "baseline_wander": bool(wander),
    }


def _median_beats(beats):
    out = {}
    for g, keys in (("P", ["on"]), ("QRS", ["on", "off"]), ("T", ["off"])):
        vals = [b[g] for b in beats if b.get(g)]
        out[g] = {k: float(np.median([v[k] for v in vals])) for k in keys} if vals else None
    return out
