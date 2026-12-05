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
# Step 1 rhythms give identical truth to v1.
GENERATOR_VERSION = "v2"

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
    hr_target: float
    pr_target: float
    qrs_target: float
    qtc_target: float
    axis_deg: float
    rr_jitter: float
    waves: list = field(default_factory=list)


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def sample_params(seed: int, hr_range=(55, 85)) -> ECGParams:
    """Sample a normal-sinus ECG (Step 1 slice: one rhythm family)."""
    rng = np.random.default_rng(seed)
    hr = rng.uniform(*hr_range)
    rr = 60.0 / hr
    W = rng.uniform(0.075, 0.110)            # QRS width target
    pr = rng.uniform(0.12, 0.20)
    qtc = rng.uniform(0.38, 0.46)
    qt = qtc * rr ** (1 / 3)                 # Fridericia, seconds
    axis = rng.uniform(-10, 80)
    a = np.radians(axis)
    k = 2.146                                 # Gaussian half-width at 10% of peak, in sigmas

    qrs_on = -0.3 * W - k * 0.08 * W
    p_dur = rng.uniform(0.08, 0.11)
    sp = p_dur / (2 * k)
    t_end = qrs_on + qt
    s_t2 = rng.uniform(0.032, 0.040)
    s_t1 = rng.uniform(0.040, 0.050)
    t2c = t_end - k * s_t2
    t1c = t2c - rng.uniform(0.04, 0.06)

    aR, aQ, aS = rng.uniform(1.0, 1.6), rng.uniform(0.12, 0.25), rng.uniform(0.35, 0.6)
    aP, aT1, aT2 = rng.uniform(0.12, 0.20), rng.uniform(0.25, 0.40), rng.uniform(0.10, 0.20)
    waves = [
        Wave("P", "P", qrs_on - pr + k * sp, sp, list(aP * _unit([np.cos(np.radians(55)), np.sin(np.radians(55)), 0.25]))),
        Wave("Q", "QRS", -0.3 * W, 0.08 * W, list(aQ * _unit([-0.7, -0.2, 0.7]))),
        Wave("R", "QRS", 0.0, 0.10 * W, list(aR * _unit([np.cos(a), np.sin(a), -0.35]))),
        Wave("S", "QRS", 0.3 * W, 0.09 * W, list(aS * _unit([-0.5, -0.6, -0.8]))),
        Wave("T1", "T", t1c, s_t1, list(aT1 * _unit([np.cos(a + 0.26), np.sin(a + 0.26), 0.45]))),
        Wave("T2", "T", t2c, s_t2, list(aT2 * _unit([np.cos(a - 0.61), np.sin(a - 0.61), -0.15]))),
    ]
    return ECGParams(seed, hr, pr, W, qtc, axis, rr_jitter=0.02, waves=waves)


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
#   "normal"  sinus P + conducted QRS + T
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


def build_beats(p: ECGParams, anchors: np.ndarray) -> list:
    """Step 1 rhythm: every beat is a normal beat sharing the template waves."""
    return [Beat(float(a), "normal", p.waves) for a in anchors]


def synthesize(p: ECGParams, fs=1000, duration=10.0, beats=None):
    """Return (t, signals[12, n], beats)."""
    L = lead_matrix()
    t = np.arange(0, duration, 1 / fs)
    if beats is None:
        beats = build_beats(p, beat_anchors(p, duration))
    sig = np.zeros((12, t.size))
    for b in beats:
        for w in b.waves:
            g = np.exp(-0.5 * ((t - b.anchor - w.t) / w.sigma) ** 2)
            sig += np.outer(L @ np.array(w.vec), g)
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
    "hr_bpm": "global: 60 / mean RR of ventricular beats on the lead II rhythm strip",
    "pr_ms": "global: earliest P onset to earliest QRS onset across visible leads, median over normal beats",
    "qrs_ms": "global: earliest QRS onset to latest QRS offset across visible leads, median over normal beats",
    "qt_ms": "global: earliest QRS onset to latest T end across visible leads, median over normal beats",
    "qtc_f_ms": "global: median QT / mean RR^(1/3), seconds (Fridericia)",
}


def truth(p: ECGParams, beats: list) -> dict:
    bt = beat_truth(beats)
    anchors = np.array([b["anchor"] for b in bt])
    vent = np.array([b["anchor"] for b in bt if b["kind"] in VENTRICULAR_KINDS])
    vis = vent[(vent >= VISIBLE[0]) & (vent <= VISIBLE[1])]
    rr = float(np.mean(np.diff(vis)))
    on_strip = [b for b in bt if b["kind"] in MEASURED_KINDS and VISIBLE[0] <= b["anchor"] <= VISIBLE[1]]
    meas = on_strip or [b for b in bt if b["kind"] in MEASURED_KINDS]
    g = {k: _median([b["global_rel"][k] for b in meas]) for k in
         ("p_on", "qrs_on", "qrs_off", "t_off", "pr_s", "qrs_s", "qt_s")}
    qt = g["qt_s"]
    ms = lambda x: None if x is None else x * 1000
    return {
        "hr_bpm": 60.0 / rr,
        "rr_s": rr,
        "pr_ms": ms(g["pr_s"]),
        "qrs_ms": ms(g["qrs_s"]),
        "qt_ms": ms(qt),
        "qtc_f_ms": None if qt is None else qt / rr ** (1 / 3) * 1000,
        "qtc_b_ms": None if qt is None else qt / rr ** 0.5 * 1000,
        "n_qrs_strip": int(vis.size),
        "n_beats_measured": len(meas),
        "global_rel": g,
        "per_lead": _median_per_lead(meas),
        "scopes": SCOPES,
        "beats": [{"anchor_s": b["anchor"], "kind": b["kind"],
                   **{k.replace("_s", "_ms"): ms(b["global_rel"][k]) for k in ("pr_s", "qrs_s", "qt_s")}}
                  for b in bt],
        "_beat_truth": bt,          # full per-beat detail (not written to the registry)
        "_anchors": anchors,
    }


def plausible(p: ECGParams, tr: dict, beats) -> tuple[bool, str]:
    bt = tr["_beat_truth"]
    qtc = tr["qtc_f_ms"]
    if qtc is None or not 330 <= qtc <= 600:
        return False, f"QTcF {qtc} ms outside 330-600"
    # Per pair of consecutive beats: QT within 60% of the following RR, and the
    # T wave ends >= 80 ms before the next beat's P onset (if it has one).
    for a, b in zip(bt[:-1], bt[1:]):
        rr = b["anchor"] - a["anchor"]
        ga, gb = a["global_rel"], b["global_rel"]
        if ga["qt_s"] is not None and ga["qt_s"] > 0.6 * rr:
            return False, "QT longer than 60% of RR"
        if ga["t_off"] is not None and gb["p_on"] is not None and ga["t_off"] + 0.080 > rr + gb["p_on"]:
            return False, "T ends within 80 ms of next P onset"
    for b in bt:
        if b["kind"] in VENTRICULAR_KINDS and b["per_lead"]["II"]["QRS"] is None:
            return False, "QRS not visible in lead II"
    return True, "ok"


def generate(seed: int, max_tries=50):
    """Return (params, t, signals, beats, truth) for the first plausible draw."""
    for k in range(max_tries):
        p = sample_params(seed * 1000 + k)
        p.seed = seed * 1000 + k
        t, sig, beats = synthesize(p)
        tr = truth(p, beats)
        ok, why = plausible(p, tr, beats)
        if ok:
            return p, t, sig, beats, tr
    raise RuntimeError(f"no plausible ECG for seed {seed}")


def params_dict(p: ECGParams) -> dict:
    return asdict(p)
