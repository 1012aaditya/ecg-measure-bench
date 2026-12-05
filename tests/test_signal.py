import numpy as np
import pytest

from core.signal.model import LEADS, generate, lead_matrix

IDX = {l: i for i, l in enumerate(LEADS)}


@pytest.mark.parametrize("seed", range(10))
def test_einthoven_and_goldberger(seed):
    _, t, sig, anchors, tr = generate(seed)
    assert np.allclose(sig[IDX["II"]], sig[IDX["I"]] + sig[IDX["III"]], atol=1e-9)
    assert np.allclose(sig[IDX["aVR"]] + sig[IDX["aVL"]] + sig[IDX["aVF"]], 0, atol=1e-9)


@pytest.mark.parametrize("seed", range(10))
def test_fridericia_and_ranges(seed):
    _, _, _, _, tr = generate(seed)
    rr = tr["rr_s"]
    assert tr["qtc_f_ms"] == pytest.approx(tr["qt_ms"] / rr ** (1 / 3))
    assert 330 <= tr["qtc_f_ms"] <= 600
    assert 40 <= tr["hr_bpm"] <= 160
    assert 60 <= tr["qrs_ms"] <= 180
    assert 90 <= tr["pr_ms"] <= 320


def test_t_end_varies_by_lead():
    _, _, _, _, tr = generate(3)
    ends = [tr["per_lead"][l]["T"]["off"] for l in LEADS if tr["per_lead"][l]["T"]]
    assert max(ends) - min(ends) > 0.005  # QT dispersion exists


def test_reproducible():
    a = generate(7)[2]
    b = generate(7)[2]
    assert np.array_equal(a, b)


def test_limb_lead_axes():
    L = lead_matrix()
    ang = lambda v: np.degrees(np.arctan2(v[1], v[0]))
    assert ang(L[IDX["I"]]) == pytest.approx(0)
    assert ang(L[IDX["II"]]) == pytest.approx(60)
    assert ang(L[IDX["aVF"]]) == pytest.approx(90)
