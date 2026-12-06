"""Coherent 12-lead ECG generator.

Wave timing follows ECGSYN's event model (McSharry et al. 2003): each wave
(P, Q, R, S, T) is a Gaussian event at a fixed position within the beat.
Unlike NeuroKit2's "multileads" mode, every wave also has a 3D cardiac dipole
vector, and each lead is the projection of that dipole onto a lead vector.
Limb leads are built from electrode potentials, so Einthoven's law
(II = I + III) and Goldberger's identity (aVR + aVL + aVF = 0) hold exactly.

Coordinates: x = patient's left, y = inferior (down), z = anterior.
All times are in seconds, amplitudes in mV.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import numpy as np

# v2: per-beat model (Beat kinds, per-beat truth, median over normal beats).
# v3: rhythm families (Step 2b). normal_sinus output is identical to v1.
# v4: optional QTc bands (normal / borderline / prolonged); without a band output equals v3.
GENERATOR_VERSION = "v4"

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
GROUPS = ("P", "QRS", "T")

# Boundary rule: a wave group starts/ends where its own envelope in a lead
# crosses BOUNDARY_FRAC of that group's peak in that lead.
BOUNDARY_FRAC = 0.10
# A lead takes part in a global measurement only if the group is visible there.
MIN_AMP = {"P": 0.05, "QRS": 0.15, "T": 0.08}


def lead_matrix() -> np.ndarray:
    """12 x 3 matrix of lead vectors (rows in LEADS order)."""
    s = np.sqrt(3.0)
    RA = np.array([-s / 2, -0.5, 0.0]) / s
    LA = np.array([s / 2, -0.5, 0.0]) / s
    LL = np.array([0.0, 1.0, 0.0]) / s
    wct = (RA + LA + LL) / 3.0  # Wilson central terminal (zero here)
    rows = {
        "I": LA - RA,
        "II": LL - RA,
        "III": LL - LA,
        "aVR": RA - (LA + LL) / 2,
        "aVL": LA - (RA + LL) / 2,
        "aVF": LL - (RA + LA) / 2,
    }
    # Precordial electrodes in the horizontal plane (angle from patient's left).
    for name, deg in {"V1": 115, "V2": 95, "V3": 75, "V4": 60, "V5": 35, "V6": 5}.items():
        r = np.radians(deg)
        rows[name] = np.array([np.cos(r), 0.15, np.sin(r)]) - wct
    return np.stack([rows[l] for l in LEADS])


@dataclass
class Wave:
    name: str
    group: str
    t: float          # centre relative to beat anchor (R centre), s
    sigma: float      # Gaussian width, s
    vec: list         # 3D dipole, mV


@dataclass
class ECGParams:
    seed: int
    hr_target: float  # sinus (atrial) rate target; ventricular for AF
    pr_target: float
    qrs_target: float
    qtc_target: float
    axis_deg: float
    rr_jitter: float
    waves: list = field(default_factory=list)   # template of a normal (conducted) beat
    rhythm: str = "normal_sinus"
    extra: dict = field(default_factory=dict)   # rhythm-specific parameters


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


K10 = 2.146  # Gaussian half-width at 10% of peak, in sigmas
MIN_ST_S = 0.030  # minimum gap, in every lead, between QRS offset and T onset

# Rhythm families (Step 2). Sampled evenly by generate.rhythm_for(seed).
RHYTHMS = ("normal_sinus", "sinus_brady", "sinus_tachy", "sinus_arrhythmia",
           "af", "pvc", "avb1", "mobitz1", "bbb")


def _rhythm_overrides(rhythm: str, r2, hr: float, pr: float, W: float) -> tuple:
    """Rhythm-specific rate / PR / QRS draws and extra parameters (own rng)."""
    extra = {}
    if rhythm == "sinus_brady":
        hr = r2.uniform(40, 55)
    elif rhythm == "sinus_tachy":
        # Above ~125 bpm the T wave runs into the next P (T-P fusion) and the
        # PR / QT boundaries stop being measurable; such ECGs are out of scope.
        hr, pr = r2.uniform(100, 125), r2.uniform(0.12, 0.16)
    elif rhythm == "sinus_arrhythmia":
        extra = {"ra_amp": r2.uniform(0.10, 0.18), "ra_period_s": r2.uniform(3.0, 5.0),
                 "ra_phase": r2.uniform(0, 2 * np.pi)}
    elif rhythm == "af":
        hr = r2.uniform(60, 110)
        # Fine AF: f-waves ~0.015-0.035 mV peak. Coarser waves exceed the 10% T-end
        # threshold and make QT ambiguous (coarse AF is a later difficulty knob).
        comps = []
        base = np.array([-0.3, 0.5, 0.8])
        for _ in range(3):
            comps.append({"f_hz": r2.uniform(4.0, 8.0), "phase": r2.uniform(0, 2 * np.pi),
                          "vec": list(r2.uniform(0.005, 0.012) * _unit(base + r2.normal(0, 0.3, 3)))})
        extra = {"rr_cv": r2.uniform(0.12, 0.22), "fib": comps,
                 "fib_mod_hz": r2.uniform(0.2, 0.5), "fib_mod_phase": r2.uniform(0, 2 * np.pi)}
    elif rhythm == "pvc":
        extra = {"n_pvc": int(r2.integers(1, 3)), "pvc_qrs_s": r2.uniform(0.13, 0.16),
                 "pvc_amp": r2.uniform(1.0, 1.5),
                 "pvc_dir": list(_unit([r2.uniform(-1, 1), r2.uniform(-0.2, 1), r2.uniform(-0.8, 0.8)]))}
    elif rhythm == "avb1":
        pr = r2.uniform(0.21, 0.30)
    elif rhythm == "mobitz1":
        hr, pr = r2.uniform(55, 80), r2.uniform(0.14, 0.20)
        extra = {"cycle": int(r2.integers(3, 6)), "pr_inc_s": r2.uniform(0.05, 0.08),
                 "cycle_phase": int(r2.integers(0, 5))}
    elif rhythm == "bbb":
        extra = {"bbb": str(r2.choice(["RBBB", "LBBB"])), "qrs_target_s": r2.uniform(0.125, 0.16)}
        # Calibrated so the truth QRS (10% rule, all leads) lands on the target.
        W = extra["qrs_target_s"] / (1.115 if extra["bbb"] == "RBBB" else 0.903)
    return hr, pr, W, extra


def _pr_max(rhythm, pr, extra):
    if rhythm == "mobitz1":
        inc = extra["pr_inc_s"]
        return pr + sum(inc * 0.5 ** i for i in range(extra["cycle"] - 2))
    return pr


def _rr_min_factor(rhythm, extra):
    if rhythm == "sinus_arrhythmia":
        return 1 - extra["ra_amp"] - 0.03
    return 1 - 0.06


# QTc bands (Step 3): without them QTc never exceeds 460 ms and threshold questions
# (QTc > 470 / >= 500) would all be "no". Band draws use their own generator, so
# calls without a band are unchanged. Long QT needs QT up to 65% of the RR.
# Targets sit ~15 ms above the intended truth band: the truth QT (earliest QRS onset to
# latest T end, 10% rule) comes out shorter than the target QT.
QTC_BANDS = {"normal": (0.39, 0.45), "borderline": (0.455, 0.495), "prolonged": (0.495, 0.58)}
BAND_ORDER = ("normal", "borderline", "prolonged")


def qtc_band_of(qtc_ms: float) -> str:
    """Band label from the truth QTcF: < 440 normal, 440-480 borderline, >= 480 prolonged."""
    return "normal" if qtc_ms < 440 else ("borderline" if qtc_ms < 480 else "prolonged")
QT_RR_MAX = 0.60
QT_RR_MAX_BANDED = 0.65


def _qtc_feasible_max(rhythm, hr, pr, extra, qt_rr_max) -> float:
    """Largest QTc (s) that keeps QT <= qt_rr_max x RR and the T-P gap measurable."""
    rr = 60.0 / hr
    rr_min = rr * _rr_min_factor(rhythm, extra)
    if rhythm == "af":
        qt_max = qt_rr_max * rr * (1 - extra["rr_cv"])
    else:
        qt_max = min(qt_rr_max * rr_min, rr_min - _pr_max(rhythm, pr, extra) - gap_rule(hr) - 0.01)
    return qt_max / rr ** (1 / 3)


def sample_params(seed: int, hr_range=(55, 85), rhythm: str = "normal_sinus",
                  qtc_band: str | None = None) -> ECGParams:
    """Sample one ECG of a rhythm family.

    The base draws are identical in order to Step 1, so "normal_sinus" output
    is unchanged. Other rhythms override some draws from a second generator
    and redraw QTc inside the range that keeps the T-P gap measurable.
    """
    rng = np.random.default_rng(seed)
    hr = rng.uniform(*hr_range)
    W = rng.uniform(0.075, 0.110)            # QRS width target
    pr = rng.uniform(0.12, 0.20)
    qtc = rng.uniform(0.38, 0.46)
    axis = rng.uniform(-10, 80)
    p_dur = rng.uniform(0.08, 0.11)
    s_t2 = rng.uniform(0.032, 0.040)
    s_t1 = rng.uniform(0.040, 0.050)
    t1_gap = rng.uniform(0.04, 0.06)
    aR, aQ, aS = rng.uniform(1.0, 1.6), rng.uniform(0.12, 0.25), rng.uniform(0.35, 0.6)
    aP, aT1, aT2 = rng.uniform(0.12, 0.20), rng.uniform(0.25, 0.40), rng.uniform(0.10, 0.20)

    extra = {}
    if rhythm != "normal_sinus":
        if rhythm not in RHYTHMS:
            raise ValueError(f"unknown rhythm {rhythm}")
        r2 = np.random.default_rng([seed, 7])
        hr, pr, W, extra = _rhythm_overrides(rhythm, r2, hr, pr, W)
        rr = 60.0 / hr
        rr_min = rr * _rr_min_factor(rhythm, extra)
        if rhythm == "af":
            qt_max = 0.6 * rr * (1 - extra["rr_cv"])
        else:
            gap = gap_rule(hr)
            qt_max = min(0.6 * rr_min, rr_min - _pr_max(rhythm, pr, extra) - gap - 0.01)
        lo = 0.36 if rhythm == "sinus_tachy" else 0.38
        hi = min(0.46, qt_max / rr ** (1 / 3))
        qtc = r2.uniform(lo, max(hi, lo + 0.005))   # infeasible -> rejected by plausible()

    if qtc_band is not None:
        # band draw, clipped to what this rate/PR allows (the label is re-derived from truth)
        lo_b, hi_b = QTC_BANDS[qtc_band]
        hi_f = _qtc_feasible_max(rhythm, hr, pr, extra, QT_RR_MAX_BANDED)
        r3 = np.random.default_rng([seed, 61])
        top = min(hi_b, hi_f)
        qtc = r3.uniform(lo_b, top) if top > lo_b + 0.005 else r3.uniform(lo_b, lo_b + 0.005)
        extra["qtc_band_target"] = qtc_band
        extra["qt_rr_max"] = QT_RR_MAX_BANDED

    rr = 60.0 / hr
    qt = qtc * rr ** (1 / 3)                 # Fridericia, seconds
    a = np.radians(axis)
    k = K10
    qrs_on = -0.3 * W - k * 0.08 * W
    sp = p_dur / (2 * k)
    t_end = qrs_on + qt
    t2c = t_end - k * s_t2
    t1c = t2c - t1_gap

    vR = [np.cos(a), np.sin(a), -0.35]
    vT1 = [np.cos(a + 0.26), np.sin(a + 0.26), 0.45]
    vT2 = [np.cos(a - 0.61), np.sin(a - 0.61), -0.15]
    vQ = aQ * _unit([-0.7, -0.2, 0.7])
    extra_qrs = []
    bbb = extra.get("bbb")
    if bbb == "RBBB":
        # Late rightward-anterior forces: R' in V1, broad S in I and V6.
        extra_qrs = [Wave("Rp", "QRS", 0.45 * W, 0.12 * W, list(0.6 * aR * _unit([-0.6, 0.1, 0.8])))]
        vT1, vT2 = [np.cos(a + 0.26), np.sin(a + 0.26), -0.6], [np.cos(a - 0.61), np.sin(a - 0.61), -0.5]
    elif bbb == "LBBB":
        # No septal q; broad notched leftward-posterior R; discordant T.
        vQ = 0.03 * _unit([-0.7, -0.2, 0.7])
        vR = [np.cos(a), np.sin(a), -0.8]
        extra_qrs = [Wave("R2", "QRS", 0.45 * W, 0.12 * W, list(0.7 * aR * _unit(vR)))]
        vT1, vT2 = [-np.cos(a), -np.sin(a), 0.6], [-np.cos(a - 0.4), -np.sin(a - 0.4), 0.5]

    waves = [
        Wave("P", "P", qrs_on - pr + k * sp, sp, list(aP * _unit([np.cos(np.radians(55)), np.sin(np.radians(55)), 0.25]))),
        Wave("Q", "QRS", -0.3 * W, 0.08 * W, list(vQ)),
        Wave("R", "QRS", 0.0, 0.10 * W, list(aR * _unit(vR))),
        Wave("S", "QRS", 0.3 * W, 0.09 * W, list(aS * _unit([-0.5, -0.6, -0.8]))),
        *extra_qrs,
        Wave("T1", "T", t1c, s_t1, list(aT1 * _unit(vT1))),
        Wave("T2", "T", t2c, s_t2, list(aT2 * _unit(vT2))),
    ]
    if rhythm != "normal_sinus":
        # Keep an ST segment: T1's 10% onset >= MIN_ST_S + 5 ms after the latest QRS
        # component's 10% offset (narrows T1 at fast rates instead of fusing T into QRS).
        q_off = max(w.t + k * w.sigma for w in waves if w.group == "QRS")
        i1 = next(i for i, w in enumerate(waves) if w.name == "T1")
        w1 = waves[i1]
        s_max = (w1.t - q_off - MIN_ST_S - 0.005) / k
        if s_max < w1.sigma:
            waves[i1] = Wave(w1.name, w1.group, w1.t, max(s_max, 0.015), w1.vec)
    if rhythm == "af":
        waves = [w for w in waves if w.group != "P"]
    extra.update({"qrs_on_rel": qrs_on, "p_sigma": sp})
    return ECGParams(seed, hr, pr, W, qtc, axis, rr_jitter=0.02, waves=waves, rhythm=rhythm, extra=extra)


def gap_rule(hr: float) -> float:
    """Minimum T end -> next P onset gap (s). Relaxed above 100 bpm."""
    return 0.080 if hr < 100 else 0.040


def beat_anchors(p: ECGParams, duration=10.0) -> np.ndarray:
    rng = np.random.default_rng(p.seed + 1_000_003)
    rr = 60.0 / p.hr_target
    t, out = 0.45, []
    while t < duration + 0.6:
        out.append(t)
        t += rr * (1 + rng.normal(0, p.rr_jitter))
    return np.array(out)


# ---------- beats ----------
# Every beat carries its own kind and wave list (times relative to its anchor,
# the R centre). Truth is computed per beat; global measures take the median
# over normal (sinus-conducted) beats. Kinds:
#   "normal"  conducted beat: P (absent in AF) + QRS + T
#   "pvc"     premature ventricular beat: no P, wide QRS; excluded from PR/QRS/QT/QTc
#   "dropped" P wave with no QRS (e.g. Mobitz I); not a ventricular beat
BEAT_KINDS = ("normal", "pvc", "dropped")
MEASURED_KINDS = ("normal",)          # beats that feed global interval truth
VENTRICULAR_KINDS = ("normal", "pvc")  # beats that count towards heart rate


@dataclass
class Beat:
    anchor: float     # s, R centre (for "dropped": where the R would have been)
    kind: str
    waves: list       # list[Wave], times relative to anchor


def _with_pr(p: ECGParams, pr: float, keep=("P", "QRS", "T")) -> list:
    """Template waves with the P wave moved to give this PR."""
    q_on, sp = p.extra.get("qrs_on_rel"), p.extra.get("p_sigma")
    out = []
    for w in p.waves:
        if w.group not in keep:
            continue
        if w.group == "P":
            w = Wave(w.name, w.group, q_on - pr + K10 * sp, w.sigma, w.vec)
        out.append(w)
    return out


def _pvc_waves(p: ECGParams) -> list:
    e = p.extra
    d = np.array(e["pvc_dir"])
    width = e["pvc_qrs_s"]
    s_main = width / (2 * K10) * 0.8
    return [
        Wave("V", "QRS", 0.0, s_main, list(e["pvc_amp"] * d)),
        Wave("Vb", "QRS", 0.35 * width, 0.5 * s_main, list(-0.3 * e["pvc_amp"] * d)),
        Wave("VT", "T", 0.5 * width + 0.17, 0.06, list(-0.35 * d)),   # discordant T
    ]


def build_beats(p: ECGParams, anchors=None, duration=10.0) -> list:
    """Beat list for p.rhythm. `anchors` overrides sinus timing for regular rhythms."""
    rr = 60.0 / p.hr_target
    rng = np.random.default_rng([p.seed, 11])
    rh = p.rhythm
    if rh in ("normal_sinus", "sinus_brady", "sinus_tachy", "avb1", "bbb", "pvc"):
        anchors = beat_anchors(p, duration) if anchors is None else anchors
        beats = [Beat(float(a), "normal", p.waves) for a in anchors]
        if rh == "pvc":
            cand = [i for i in range(2, len(beats) - 2) if 1.5 <= beats[i].anchor <= 8.5]
            chosen = []
            for i in rng.permutation(cand):
                if all(abs(i - j) >= 3 for j in chosen):
                    chosen.append(int(i))
                if len(chosen) == p.extra["n_pvc"]:
                    break
            pw = _pvc_waves(p)
            for i in chosen:   # premature beat replaces sinus beat i; full compensatory pause
                c = rng.uniform(0.60, 0.75)
                beats[i] = Beat(float(beats[i - 1].anchor + c * rr), "pvc", pw)
        return beats
    if rh == "sinus_arrhythmia":
        e = p.extra
        t, out = 0.45, []
        while t < duration + 0.6:
            out.append(Beat(float(t), "normal", p.waves))
            t += rr * (1 + e["ra_amp"] * np.sin(2 * np.pi * t / e["ra_period_s"] + e["ra_phase"])) \
                 * (1 + rng.normal(0, 0.01))
        return out
    if rh == "af":
        qt = p.qtc_target * rr ** (1 / 3)
        floor = max(0.36, qt / 0.6 + 0.01)
        t, out = 0.45, []
        while t < duration + 0.6:
            out.append(Beat(float(t), "normal", p.waves))
            while True:
                d = rr * (1 + p.extra["rr_cv"] * rng.normal())
                if floor <= d <= 2.0:
                    break
            t += d
        return out
    if rh == "mobitz1":
        e = p.extra
        n, pp = e["cycle"], rr
        prs = [p.pr_target + sum(e["pr_inc_s"] * 0.5 ** i for i in range(j)) for j in range(n - 1)]
        q_on = e["qrs_on_rel"]
        t_p = 0.45 + q_on - p.pr_target     # first P onset if first beat were conducted at PR0
        out, j = [], 0
        while True:
            pos = (j + e["cycle_phase"]) % n
            dropped = pos == n - 1
            pr = prs[-1] if dropped else prs[pos]
            anchor = t_p - (q_on - pr)
            if anchor >= duration + 0.6:
                break
            if dropped:
                out.append(Beat(float(anchor), "dropped", _with_pr(p, pr, keep=("P",))))
            else:
                out.append(Beat(float(anchor), "normal", _with_pr(p, pr)))
            t_p += pp
            j += 1
        return out
    raise ValueError(f"unknown rhythm {rh}")


def fib_signal(p: ECGParams, t: np.ndarray) -> np.ndarray:
    """Atrial fibrillatory baseline (12 x n), a rotating 3D dipole: leads stay coherent."""
    L = lead_matrix()
    e = p.extra
    env = 1 + 0.3 * np.sin(2 * np.pi * e["fib_mod_hz"] * t + e["fib_mod_phase"])
    out = np.zeros((12, t.size))
    for c in e["fib"]:
        out += np.outer(L @ np.array(c["vec"]), env * np.sin(2 * np.pi * c["f_hz"] * t + c["phase"]))
    return out


def synthesize(p: ECGParams, fs=1000, duration=10.0, beats=None):
    """Return (t, signals[12, n], beats)."""
    L = lead_matrix()
    t = np.arange(0, duration, 1 / fs)
    if beats is None:
        beats = build_beats(p, duration=duration)
    sig = np.zeros((12, t.size))
    for b in beats:
        for w in b.waves:
            g = np.exp(-0.5 * ((t - b.anchor - w.t) / w.sigma) ** 2)
            sig += np.outer(L @ np.array(w.vec), g)
    if p.extra.get("fib"):
        sig += fib_signal(p, t)
    return t, sig, beats


def lead_fiducials(waves, dt=0.0002):
    """Per-lead onset/offset of each group relative to the beat anchor.

    Computed from each group's own clean component signal, so it is exact
    for the generator and independent of neighbouring waves.
    Accepts a wave list (one beat) or an ECGParams (its template waves).
    """
    if isinstance(waves, ECGParams):
        waves = waves.waves
    L = lead_matrix()
    tt = np.arange(-0.6, 0.8, dt)
    out = {}
    for li, lead in enumerate(LEADS):
        out[lead] = {}
        for g in GROUPS:
            s = np.zeros_like(tt)
            for w in waves:
                if w.group == g:
                    s += (L[li] @ np.array(w.vec)) * np.exp(-0.5 * ((tt - w.t) / w.sigma) ** 2)
            peak = np.abs(s).max()
            if peak < MIN_AMP[g]:
                out[lead][g] = None
                continue
            idx = np.nonzero(np.abs(s) >= BOUNDARY_FRAC * peak)[0]
            out[lead][g] = {"on": float(tt[idx[0]]), "off": float(tt[idx[-1]]), "peak_mv": float(peak)}
    return out


def global_intervals(fid: dict) -> dict:
    """Global boundaries of one beat; None for a group not visible in any lead."""
    def collect(g, key):
        return [fid[l][g][key] for l in LEADS if fid[l][g] is not None]
    p_ons, q_ons = collect("P", "on"), collect("QRS", "on")
    q_offs, t_offs = collect("QRS", "off"), collect("T", "off")
    p_on = min(p_ons) if p_ons else None
    q_on = min(q_ons) if q_ons else None
    q_off = max(q_offs) if q_offs else None
    t_off = max(t_offs) if t_offs else None
    return {"p_on": p_on, "qrs_on": q_on, "qrs_off": q_off, "t_off": t_off,
            "pr_s": None if p_on is None or q_on is None else q_on - p_on,
            "qrs_s": None if q_on is None or q_off is None else q_off - q_on,
            "qt_s": None if q_on is None or t_off is None else t_off - q_on}


def beat_truth(beats: list) -> list:
    """Fiducials and global boundaries per beat (shared wave lists computed once)."""
    cache, out = {}, []
    for b in beats:
        key = id(b.waves)
        if key not in cache:
            fid = lead_fiducials(b.waves)
            cache[key] = (fid, global_intervals(fid))
        fid, g = cache[key]
        out.append({"anchor": b.anchor, "kind": b.kind, "per_lead": fid, "global_rel": g})
    return out


def _median(vals):
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None


def _median_per_lead(bts: list) -> dict:
    """Per-lead fiducials: median over beats where the group is visible in that lead."""
    out = {}
    for lead in LEADS:
        out[lead] = {}
        for g in GROUPS:
            vis = [b["per_lead"][lead][g] for b in bts if b["per_lead"][lead][g] is not None]
            out[lead][g] = None if not vis else {k: float(np.median([v[k] for v in vis]))
                                                 for k in ("on", "off", "peak_mv")}
    return out


VISIBLE = (0.35, 9.9)  # anchors used for rate (rhythm strip, past the label zone)

# How each reference value is defined (stored with the truth, copied to questions).
SCOPES = {
    "hr_bpm": "global: 60 / mean RR of ventricular beats (normal + PVC) on the lead II rhythm strip",
    "pr_ms": "global: earliest P onset to earliest QRS onset across visible leads, median over normal "
             "beats; undefined if there are no P waves (AF) or PR varies beat to beat by > 40 ms (Mobitz I)",
    "qrs_ms": "global: earliest QRS onset to latest QRS offset across visible leads, median over normal beats",
    "qt_ms": "global: earliest QRS onset to latest T end across visible leads, median over normal beats",
    "qtc_f_ms": "global: median QT / mean RR^(1/3), seconds (Fridericia)",
}
PR_VARIES_S = 0.040


def truth(p: ECGParams, beats: list) -> dict:
    bt = beat_truth(beats)
    anchors = np.array([b["anchor"] for b in bt])
    vent = np.array([b["anchor"] for b in bt if b["kind"] in VENTRICULAR_KINDS])
    vis = vent[(vent >= VISIBLE[0]) & (vent <= VISIBLE[1])]
    rr = float(np.mean(np.diff(vis)))
    rrs = np.diff(vis)
    on_strip = [b for b in bt if b["kind"] in MEASURED_KINDS and VISIBLE[0] <= b["anchor"] <= VISIBLE[1]]
    meas = on_strip or [b for b in bt if b["kind"] in MEASURED_KINDS]
    g = {k: _median([b["global_rel"][k] for b in meas]) for k in
         ("p_on", "qrs_on", "qrs_off", "t_off", "pr_s", "qrs_s", "qt_s")}
    prs = [b["global_rel"]["pr_s"] for b in meas if b["global_rel"]["pr_s"] is not None]
    pr_varies = bool(prs) and (max(prs) - min(prs) > PR_VARIES_S)
    qt = g["qt_s"]
    ms = lambda x: None if x is None else x * 1000
    return {
        "hr_bpm": 60.0 / rr,
        "rr_s": rr,
        "rr_min_s": float(rrs.min()),
        "rr_max_s": float(rrs.max()),
        "rr_cv": float(rrs.std() / rrs.mean()),
        "pr_ms": None if pr_varies else ms(g["pr_s"]),
        "pr_min_ms": ms(min(prs)) if prs else None,
        "pr_max_ms": ms(max(prs)) if prs else None,
        "qrs_ms": ms(g["qrs_s"]),
        "qt_ms": ms(qt),
        "qtc_f_ms": None if qt is None else qt / rr ** (1 / 3) * 1000,
        "qtc_b_ms": None if qt is None else qt / rr ** 0.5 * 1000,
        "n_qrs_strip": int(vis.size),
        "n_beats_measured": len(meas),
        "n_pvc_strip": sum(b["kind"] == "pvc" and VISIBLE[0] <= b["anchor"] <= VISIBLE[1] for b in bt),
        "n_dropped_strip": sum(b["kind"] == "dropped" and VISIBLE[0] <= b["anchor"] <= VISIBLE[1] for b in bt),
        "global_rel": g,
        "per_lead": _median_per_lead(meas),
        "scopes": SCOPES,
        "beats": [{"anchor_s": b["anchor"], "kind": b["kind"],
                   **{k.replace("_s", "_ms"): ms(b["global_rel"][k]) for k in ("pr_s", "qrs_s", "qt_s")}}
                  for b in bt],
        "_beat_truth": bt,          # full per-beat detail (not written to the registry)
        "_anchors": anchors,
    }


def rhythm_label_ok(p: ECGParams, tr: dict) -> tuple[bool, str]:
    """The rhythm's defining criterion must hold on the truth, not just the targets."""
    rh = p.rhythm
    hr, pr, qrs = tr["hr_bpm"], tr["pr_ms"], tr["qrs_ms"]
    checks = {
        "normal_sinus": True,
        "sinus_brady": hr < 60,
        "sinus_tachy": hr > 100,
        "sinus_arrhythmia": tr["rr_max_s"] - tr["rr_min_s"] >= 0.12,
        "af": pr is None and tr["pr_min_ms"] is None and tr["rr_cv"] >= 0.08,
        "pvc": tr["n_pvc_strip"] >= 1 and all(b["qrs_ms"] >= 120 for b in tr["beats"] if b["kind"] == "pvc"),
        "avb1": pr is not None and pr > 200,
        "mobitz1": tr["n_dropped_strip"] >= 1 and pr is None and tr["pr_max_ms"] > 200,
        "bbb": qrs is not None and qrs >= 120,
    }
    if rh != "normal_sinus" and rh != "bbb" and rh != "pvc" and qrs is not None and qrs >= 120:
        return False, "QRS >= 120 ms outside the BBB family"
    return (True, "ok") if checks[rh] else (False, f"{rh} criterion not met")


# Composite signal must sit below the QRS threshold this long next to the QRS:
# longer than the pixel delineator's 16 ms bridge, with margin.
QUIET_OFF_S, QUIET_ON_S = 0.025, 0.018
QUIET_MARGIN = 1.0  # no margin: >0.75-0.9 rejects half of all clean, measurable ECGs
QUIET_SLACK_MS = 6


def qrs_boundaries_observable(beats: list) -> tuple[bool, str]:
    """In every lead, the whole beat (P + QRS + T, not the QRS alone) must fall below
    10% of the QRS peak for QUIET_OFF_S / QUIET_ON_S right after the QRS offset and right before its
    onset; otherwise the boundary cannot be seen on paper (T or P fused with QRS)."""
    L = lead_matrix()
    tt = np.arange(-0.6, 0.8, 0.001)
    seen = set()
    for b in beats:
        if b.kind != "normal" or id(b.waves) in seen:
            continue
        seen.add(id(b.waves))
        comp = np.zeros((12, tt.size))
        qrs = np.zeros((12, tt.size))
        for w in b.waves:
            g = np.exp(-0.5 * ((tt - w.t) / w.sigma) ** 2)
            comp += np.outer(L @ np.array(w.vec), g)
            if w.group == "QRS":
                qrs += np.outer(L @ np.array(w.vec), g)
        for li in range(12):
            pk = np.abs(qrs[li]).max()
            if pk < MIN_AMP["QRS"]:
                continue
            idx = np.nonzero(np.abs(qrs[li]) >= BOUNDARY_FRAC * pk)[0]
            on, off = idx[0], idx[-1]
            thr = QUIET_MARGIN * BOUNDARY_FRAC * pk
            n_off, n_on = int(round(QUIET_OFF_S / 0.001)), int(round(QUIET_ON_S / 0.001))
            a = np.abs(comp[li])
            # a quiet run must start within 5 ms of the true boundary
            if not any(a[off + 1 + k: off + 1 + k + n_off].max() < thr for k in range(QUIET_SLACK_MS)):
                return False, "QRS offset not observable (T fused with QRS)"
            if not any(a[max(on - k - n_on, 0): on - k].max() < thr for k in range(QUIET_SLACK_MS)):
                return False, "QRS onset not observable (P fused with QRS)"
    return True, "ok"


def plausible(p: ECGParams, tr: dict, beats, sig=None) -> tuple[bool, str]:
    bt = tr["_beat_truth"]
    qtc = tr["qtc_f_ms"]
    if qtc is None or not 330 <= qtc <= 600:
        return False, "QTcF outside 330-600 ms"
    gap = gap_rule(tr["hr_bpm"])
    # Per pair of consecutive beats: QT within 60% of the following sinus RR; the
    # T wave ends >= gap before the next beat's P onset (if it has one) and >= 40 ms
    # before the next QRS onset (no R-on-T).
    for a, b in zip(bt[:-1], bt[1:]):
        rr = b["anchor"] - a["anchor"]
        ga, gb = a["global_rel"], b["global_rel"]
        if b["kind"] != "pvc" and ga["qt_s"] is not None and ga["qt_s"] > p.extra.get("qt_rr_max", QT_RR_MAX) * rr:
            return False, "QT too long for the RR"
        if ga["t_off"] is not None and gb["p_on"] is not None and ga["t_off"] + gap > rr + gb["p_on"]:
            return False, f"T ends within {gap * 1000:.0f} ms of next P onset"
        if ga["t_off"] is not None and gb["qrs_on"] is not None and ga["t_off"] + 0.040 > rr + gb["qrs_on"]:
            return False, "T ends within 40 ms of next QRS onset"
    for b in bt:
        if b["kind"] in VENTRICULAR_KINDS and b["per_lead"]["II"]["QRS"] is None:
            return False, "QRS not visible in lead II"
    pl = tr["per_lead"]
    st = [pl[l]["T"]["on"] - pl[l]["QRS"]["off"] for l in LEADS if pl[l]["T"] and pl[l]["QRS"]]
    if st and min(st) < MIN_ST_S:
        return False, "no ST segment (T starts within 30 ms of QRS offset)"
    ok, why = qrs_boundaries_observable(beats)
    if not ok:
        return ok, why
    # Beat detection on the rhythm strip (threshold 0.55 x typical R) needs every
    # QRS clearly above it and every T wave clearly below it.
    qii = [b["per_lead"]["II"]["QRS"]["peak_mv"] for b in bt if b["kind"] in VENTRICULAR_KINDS]
    tii = [b["per_lead"]["II"]["T"]["peak_mv"] for b in bt
           if b["kind"] in VENTRICULAR_KINDS and b["per_lead"]["II"]["T"]]
    med = float(np.median(qii))
    if tii and max(tii) > 0.50 * med:
        return False, "T wave too tall relative to QRS in lead II"
    if min(qii) < 0.65 * med:
        return False, "a QRS in lead II is too small to detect"
    if p.rhythm != "normal_sinus":
        ok, why = rhythm_label_ok(p, tr)
        if not ok:
            return ok, why
    return True, "ok"


def generate(seed: int, max_tries=50, rhythm: str = "normal_sinus", qtc_band: str | None = None):
    """Return (params, t, signals, beats, truth) for the first plausible draw.

    truth["tries"] / truth["rejections"] record how many draws were rejected and why.
    """
    rejections = {}
    for k in range(max_tries):
        p = sample_params(seed * 1000 + k, rhythm=rhythm, qtc_band=qtc_band)
        p.seed = seed * 1000 + k
        t, sig, beats = synthesize(p)
        tr = truth(p, beats)
        ok, why = plausible(p, tr, beats, sig)
        if ok:
            tr["tries"] = k + 1
            tr["rejections"] = rejections
            return p, t, sig, beats, tr
        rejections[why] = rejections.get(why, 0) + 1
    raise RuntimeError(f"no plausible {rhythm} ECG for seed {seed}: {rejections}")


def params_dict(p: ECGParams) -> dict:
    return asdict(p)
