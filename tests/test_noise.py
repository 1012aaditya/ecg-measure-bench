"""Step 2d signal noise: coherent electrode-level noise, SNR logging, the pixel
pipeline's noise conditioning, and clean-twin verification of noisy questions."""
import numpy as np
import pytest

from core.signal.model import LEADS, RHYTHMS, generate
from core.signal.noise import make_noise, snr_db, NOISE_TYPES
from core.render.paper import render
from core.verify.pixel import measure
from core.verify.adjudicate import adjudicate
from core.questions.templates import make_questions
from scripts.generate import noise_for, rhythm_for

IDX = {l: i for i, l in enumerate(LEADS)}


@pytest.fixture(scope="module")
def ecg():
    return generate(2, rhythm="normal_sinus")


@pytest.mark.parametrize("kind", NOISE_TYPES)
@pytest.mark.parametrize("sev", [1, 2, 3])
def test_noise_keeps_leads_coherent(ecg, kind, sev):
    t = ecg[1]
    n, meta = make_noise(t, kind, sev, 7)
    assert np.allclose(n[IDX["II"]], n[IDX["I"]] + n[IDX["III"]], atol=1e-12)
    assert np.allclose(n[IDX["aVR"]] + n[IDX["aVL"]] + n[IDX["aVF"]], 0, atol=1e-12)
    assert meta["type"] == kind and meta["severity"] == sev
    assert n.std() > 0


def test_severity_zero_is_silent(ecg):
    n, meta = make_noise(ecg[1], "emg", 0, 1)
    assert not n.any() and meta["severity"] == 0


def test_noise_reproducible_and_seeded(ecg):
    t = ecg[1]
    a, b, c = make_noise(t, "mixed", 2, 5)[0], make_noise(t, "mixed", 2, 5)[0], make_noise(t, "mixed", 2, 6)[0]
    assert np.array_equal(a, b) and not np.array_equal(a, c)


@pytest.mark.parametrize("kind", NOISE_TYPES)
def test_snr_falls_with_severity(ecg, kind):
    t, sig = ecg[1], ecg[2]
    med = [snr_db(sig, make_noise(t, kind, s, 3)[0])["median"] for s in (1, 2, 3)]
    assert med[0] > med[1] > med[2]


def test_motion_reaches_the_limb_leads(ecg):
    for seed in range(10):
        n, _ = make_noise(ecg[1], "motion", 2, seed)
        assert np.abs(n[[IDX["I"], IDX["II"], IDX["III"]]]).max() > 0.05


def test_every_rhythm_meets_every_noise_type():
    pairs = {(rhythm_for(s), noise_for(s)[0]) for s in range(len(RHYTHMS) * len(NOISE_TYPES))}
    assert len(pairs) == len(RHYTHMS) * len(NOISE_TYPES)
    for k in NOISE_TYPES:
        assert {noise_for(s)[1] for s in range(15 * 3) if noise_for(s)[0] == k} == {1, 2, 3}


def _measure(ecg, tmp_path, kind=None, sev=0):
    _, t, sig, _, tr = ecg
    n = make_noise(t, kind, sev, 2)[0] if kind else 0
    img = tmp_path / f"{kind}{sev}.png"
    render(t, sig + n, img)
    return measure(str(img)), tr


def test_clean_image_uses_no_noise_filters(ecg, tmp_path):
    pix, _ = _measure(ecg, tmp_path)
    assert pix["traces_lowpassed"] == 0 and not pix["baseline_wander"]


@pytest.mark.parametrize("kind,sev,flag", [("wander", 2, "baseline_wander"), ("emg", 2, "traces_lowpassed")])
def test_noise_is_detected_and_rate_survives(ecg, tmp_path, kind, sev, flag):
    pix, tr = _measure(ecg, tmp_path, kind, sev)
    assert pix[flag]
    assert adjudicate(tr, pix)["hr_bpm"]["status"] == "agree"
    assert pix["n_qrs_strip"] == tr["n_qrs_strip"]


def test_mild_emg_intervals_recovered(ecg, tmp_path):
    pix, tr = _measure(ecg, tmp_path, "emg", 1)
    adj = adjudicate(tr, pix)
    assert all(adj[k]["status"] == "agree" for k in ("hr_bpm", "qrs_ms", "qt_ms"))


def test_noisy_questions_use_clean_twin():
    ref = {"hr_bpm": 70.0, "pr_ms": 160.0, "qrs_ms": 90.0, "qt_ms": 400.0, "qtc_f_ms": 420.0}
    twin = {k: {"status": "agree"} for k in ref}
    noisy = {**twin, "pr_ms": {"status": "disagree", "cause": "ambiguous_boundary"}}
    qs = make_questions("e_noise", "e", ref, noisy, "noise_emg_s3", "e_base", verified_by=twin)
    assert len(qs) == 5
    pr = next(q for q in qs if q["param"] == "pr_ms")
    assert pr["verified_on"] == "clean_twin" and pr["pixel_status"] == "disagree"
    twin_bad = {**twin, "qt_ms": {"status": "disagree"}}
    assert "qt_ms" not in {q["param"] for q in make_questions("e_noise", "e", ref, noisy, "n", "e_base", twin_bad)}
