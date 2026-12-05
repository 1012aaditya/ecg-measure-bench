"""Step 2b rhythm families: coherence, defining criteria on the truth, reproducibility,
and the pixel pipeline counting beats and finding intervals on each rhythm."""
import numpy as np
import pytest

from core.signal.model import LEADS, RHYTHMS, MIN_ST_S, generate
from core.render.paper import render, row_overlap
from core.verify.pixel import measure
from core.verify.adjudicate import adjudicate

IDX = {l: i for i, l in enumerate(LEADS)}
SEEDS = range(4)
CASES = [(rh, s) for rh in RHYTHMS for s in SEEDS]


@pytest.fixture(scope="module")
def ecgs():
    return {(rh, s): generate(s, rhythm=rh) for rh, s in CASES}


@pytest.mark.parametrize("rh,seed", CASES)
def test_coherent_leads(ecgs, rh, seed):
    _, _, sig, _, _ = ecgs[(rh, seed)]
    assert np.allclose(sig[IDX["II"]], sig[IDX["I"]] + sig[IDX["III"]], atol=1e-9)
    assert np.allclose(sig[IDX["aVR"]] + sig[IDX["aVL"]] + sig[IDX["aVF"]], 0, atol=1e-9)


@pytest.mark.parametrize("rh,seed", CASES)
def test_rhythm_criteria(ecgs, rh, seed):
    p, _, _, beats, tr = ecgs[(rh, seed)]
    kinds = [b.kind for b in beats]
    assert p.rhythm == rh
    assert 330 <= tr["qtc_f_ms"] <= 600
    assert tr["qtc_f_ms"] == pytest.approx(tr["qt_ms"] / tr["rr_s"] ** (1 / 3))
    if rh == "normal_sinus":
        assert set(kinds) == {"normal"} and 55 <= tr["hr_bpm"] <= 90
    if rh == "sinus_brady":
        assert 38 <= tr["hr_bpm"] < 60
    if rh == "sinus_tachy":
        assert 100 < tr["hr_bpm"] <= 130
    if rh == "sinus_arrhythmia":
        assert tr["rr_max_s"] - tr["rr_min_s"] >= 0.12 and tr["pr_ms"] is not None
    if rh == "af":
        assert tr["pr_ms"] is None and tr["rr_cv"] >= 0.08
        assert all(not any(w.group == "P" for w in b.waves) for b in beats)
    if rh == "pvc":
        assert tr["n_pvc_strip"] >= 1
        for b in tr["beats"]:
            if b["kind"] == "pvc":
                assert b["pr_ms"] is None and b["qrs_ms"] >= 120
        assert tr["qrs_ms"] < 120  # PVCs are excluded from the global QRS
    if rh == "avb1":
        assert tr["pr_ms"] > 200
    if rh == "mobitz1":
        assert tr["n_dropped_strip"] >= 1 and tr["pr_ms"] is None
        # PR lengthens beat to beat inside each group, then a P is not conducted.
        rows = tr["beats"]
        for a, b in zip(rows[:-1], rows[1:]):
            if a["kind"] == b["kind"] == "normal":
                assert b["pr_ms"] > a["pr_ms"]
    if rh == "bbb":
        assert tr["qrs_ms"] >= 120 and p.extra["bbb"] in ("RBBB", "LBBB")
    if rh not in ("bbb", "pvc"):
        assert tr["qrs_ms"] < 120


@pytest.mark.parametrize("rh,seed", CASES)
def test_st_segment_present(ecgs, rh, seed):
    tr = ecgs[(rh, seed)][4]
    pl = tr["per_lead"]
    st = [pl[l]["T"]["on"] - pl[l]["QRS"]["off"] for l in LEADS if pl[l]["T"] and pl[l]["QRS"]]
    assert min(st) >= MIN_ST_S


@pytest.mark.parametrize("rh", RHYTHMS)
def test_rhythm_reproducible(rh):
    a, b = generate(3, rhythm=rh), generate(3, rhythm=rh)
    assert np.array_equal(a[2], b[2])
    assert a[4]["qt_ms"] == b[4]["qt_ms"]


def test_rhythms_differ_from_normal():
    base = generate(1)[4]
    assert generate(1, rhythm="avb1")[4]["pr_ms"] != base["pr_ms"]


@pytest.mark.parametrize("rh", RHYTHMS)
def test_pixel_pipeline_per_rhythm(ecgs, rh, tmp_path):
    """Beat counting and every defined interval agree with the truth on seed 0."""
    _, t, sig, _, tr = ecgs[(rh, 0)]
    img = tmp_path / f"{rh}.png"
    render(t, sig, img)
    pix = measure(str(img))
    assert pix["n_qrs_strip"] == tr["n_qrs_strip"]
    assert pix["n_pvc_strip"] == tr["n_pvc_strip"]
    adj = adjudicate(tr, pix)
    for k, a in adj.items():
        if k == "calibration":
            continue
        if rh == "af" and k in ("qt_ms", "qtc_f_ms"):
            continue  # fibrillatory waves blur T end: allowed to be ambiguous
        assert a["status"] in ("agree", "not_applicable"), (k, a)


def test_row_overlap_flags_large_deflections():
    t = np.arange(0, 10, 0.001)
    sig = np.zeros((12, t.size))
    assert row_overlap(t, sig, 10.0) == []
    sig[IDX["V2"], (t > 5.2) & (t < 5.25)] = -1.5     # 15 mm down: into the row below
    assert row_overlap(t, sig, 10.0) == ["V2"]
    assert row_overlap(t, sig, 5.0) == []               # fits at 5 mm/mV
