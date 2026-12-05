"""Signal noise (Step 2d): acts on the signal, before rendering.

Noise is generated per electrode (RA, LA, LL, V1-V6) and turned into leads with
the same electrode -> lead algebra as the ECG, so Einthoven's law and
Goldberger's identity still hold exactly on the noisy signal.

Types (one per image, for clean attribution; "mixed" combines three):
  wander  baseline wander: respiration + slow drift (0.05-0.5 Hz)
  hum     mains interference at 50 or 60 Hz, unequal per electrode
  emg     muscle noise: band-limited (20-150 Hz) Gaussian noise
  motion  electrode motion: smooth bumps and a step with slow recovery on 1-2 electrodes
  mixed   wander + hum + emg at 0.7x of the severity's amplitude
Severity 0 (none) to 3 (heavy). Own seed: np.random.default_rng([seed, 41]).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from core.signal.model import LEADS

NOISE_VERSION = "v1"
ELECTRODES = ["RA", "LA", "LL", "V1", "V2", "V3", "V4", "V5", "V6"]
NOISE_TYPES = ("wander", "hum", "emg", "motion", "mixed")

# Lead-level amplitude by severity (mV): peak for wander/motion/hum, rms for emg.
LEVELS = {
    "wander": {1: 0.10, 2: 0.30, 3: 0.60},
    "hum": {1: 0.02, 2: 0.05, 3: 0.10},
    "emg": {1: 0.008, 2: 0.020, 3: 0.040},
    "motion": {1: 0.20, 2: 0.45, 3: 0.90},
}


def electrode_to_lead() -> np.ndarray:
    """12 x 9 matrix: lead potentials from electrode potentials."""
    E = {e: np.eye(9)[i] for i, e in enumerate(ELECTRODES)}
    wct = (E["RA"] + E["LA"] + E["LL"]) / 3
    rows = {
        "I": E["LA"] - E["RA"], "II": E["LL"] - E["RA"], "III": E["LL"] - E["LA"],
        "aVR": E["RA"] - (E["LA"] + E["LL"]) / 2,
        "aVL": E["LA"] - (E["RA"] + E["LL"]) / 2,
        "aVF": E["LL"] - (E["RA"] + E["LA"]) / 2,
    }
    for v in ("V1", "V2", "V3", "V4", "V5", "V6"):
        rows[v] = E[v] - wct
    return np.stack([rows[l] for l in LEADS])


def _electrodes(kind, sev, t, rng, scale=1.0) -> tuple[np.ndarray, dict]:
    """9 x n electrode noise; amplitudes are set per electrode so a lead (difference of
    two electrodes) carries roughly the LEVELS amplitude."""
    n = t.size
    amp = LEVELS[kind][sev] * scale / np.sqrt(2)
    out = np.zeros((9, n))
    meta = {}
    if kind == "wander":
        f_resp = rng.uniform(0.15, 0.40)
        f_drift = rng.uniform(0.05, 0.12)
        for i in range(9):
            out[i] = amp * (rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * f_resp * t + rng.uniform(0, 2 * np.pi))
                            + rng.uniform(0.3, 0.8) * np.sin(2 * np.pi * f_drift * t + rng.uniform(0, 2 * np.pi)))
        meta = {"resp_hz": round(f_resp, 3), "drift_hz": round(f_drift, 3)}
    elif kind == "hum":
        f = 50.0 if rng.random() < 0.7 else 60.0
        for i in range(9):
            out[i] = amp * rng.uniform(0.4, 1.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        meta = {"mains_hz": f}
    elif kind == "emg":
        fs = 1 / (t[1] - t[0])
        sos = butter(4, [20, min(150, 0.45 * fs)], btype="band", fs=fs, output="sos")
        for i in range(9):
            x = sosfiltfilt(sos, rng.normal(size=n))
            out[i] = amp * rng.uniform(0.6, 1.0) * x / x.std()
    elif kind == "motion":
        # one limb electrode (moves with the arm/leg, shows on the rhythm strip) + maybe a chest one
        hit = [int(rng.integers(0, 3))] + ([int(rng.integers(3, 9))] if rng.random() < 0.5 else [])
        events = []
        n_ev = {1: 1, 2: 2, 3: 3}[sev]
        for e in hit:
            for _ in range(n_ev):
                c, w = rng.uniform(0.5, 9.5), rng.uniform(0.10, 0.35)
                a = amp * np.sqrt(2) * rng.uniform(0.6, 1.0) * rng.choice([-1, 1])
                out[e] += a * np.exp(-0.5 * ((t - c) / w) ** 2)
                events.append({"electrode": ELECTRODES[e], "kind": "bump", "t_s": round(c, 2), "mV": round(a, 3)})
            c = rng.uniform(1.0, 9.0)
            a = amp * np.sqrt(2) * 0.6 * rng.choice([-1, 1])
            step = np.where(t >= c, a * np.exp(-(t - c) / rng.uniform(0.4, 1.0)), 0.0)
            out[e] += step
            events.append({"electrode": ELECTRODES[e], "kind": "step", "t_s": round(c, 2), "mV": round(a, 3)})
        meta = {"events": events}
    return out, meta


def make_noise(t: np.ndarray, kind: str, severity: int, seed: int) -> tuple[np.ndarray, dict]:
    """12 x n lead noise and its metadata."""
    if severity == 0 or kind == "none":
        return np.zeros((12, t.size)), {"type": "none", "severity": 0}
    if kind not in NOISE_TYPES:
        raise ValueError(f"unknown noise type {kind}")
    rng = np.random.default_rng([seed, 41])
    parts = ("wander", "hum", "emg") if kind == "mixed" else (kind,)
    scale = 0.7 if kind == "mixed" else 1.0
    el = np.zeros((9, t.size))
    meta = {"type": kind, "severity": severity, "noise_seed": [seed, 41], "parts": {}}
    for k in parts:
        e, m = _electrodes(k, severity, t, rng, scale)
        el += e
        meta["parts"][k] = {"level_mV": LEVELS[k][severity] * scale, **m}
    return electrode_to_lead() @ el, meta


def snr_db(clean: np.ndarray, noise: np.ndarray) -> dict:
    """SNR per lead: peak-to-peak of the clean signal over noise rms (dB); None = no noise
    in that lead. Summary: median and minimum over noisy leads."""
    per = {}
    for i, lead in enumerate(LEADS):
        rms = float(noise[i].std())
        pp = float(clean[i].max() - clean[i].min())
        per[lead] = None if rms < 1e-9 else round(20 * np.log10(pp / rms), 1)
    vals = [v for v in per.values() if v is not None]
    return {"per_lead": per, "median": float(np.median(vals)) if vals else None,
            "min": float(min(vals)) if vals else None}
