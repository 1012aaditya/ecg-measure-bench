"""Step 2c render knobs: the pixel pipeline reads scale and layout from the image for
every variant, annotations are correct or a single controlled trap, causes are set."""
import numpy as np
import pytest
from PIL import Image

from core.signal.model import RHYTHMS, generate
from core.render.paper import render, row_overlap, LAYOUTS
from core.verify.pixel import measure, detect_grid
from core.verify.adjudicate import adjudicate, PARAMS
from scripts.generate import VARIANTS, variant_for, machine_annotation, rhythm_for, ANN_FIELDS

KNOBS = {"base": {}, **{k: v for k, v in VARIANTS.items() if "annotation" not in v}}


@pytest.fixture(scope="module")
def ecg():
    return generate(2, rhythm="normal_sinus")


@pytest.mark.parametrize("name", list(KNOBS))
def test_scale_and_layout_read_from_image(ecg, name, tmp_path):
    _, t, sig, _, tr = ecg
    img = tmp_path / f"{name}.png"
    meta = render(t, sig, img, **KNOBS[name])
    pix = measure(str(img))
    c = pix["calibration"]
    assert (c["speed_mm_s"], c["gain_mm_mv"], c["layout"]) == (meta["speed_mm_s"], meta["gain_mm_mv"], meta["layout"])
    adj = adjudicate(tr, pix, None, meta)
    assert adj["calibration"]["status"] == "agree"
    assert adj["hr_bpm"]["status"] == "agree"
    assert pix["n_qrs_strip"] == tr["n_qrs_strip"]


@pytest.mark.parametrize("dpi", [150, 200, 300])
def test_grid_scale_sub_percent(ecg, dpi, tmp_path):
    _, t, sig, _, _ = ecg
    img = tmp_path / "g.png"
    render(t, sig, img, dpi=dpi, grid="gray")
    ppm = detect_grid(np.asarray(Image.open(img).convert("RGB")))
    assert ppm == pytest.approx(dpi / 25.4, rel=1e-3)


def test_base_settings_are_default(ecg, tmp_path):
    _, t, sig, _, _ = ecg
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    render(t, sig, a)
    render(t, sig, b, speed=25.0, gain=10.0, dpi=300, layout="3x4+II", grid="red")
    assert np.array_equal(np.asarray(Image.open(a)), np.asarray(Image.open(b)))


def test_annotation_correct_and_trap(ecg):
    tr = ecg[4]
    ok = machine_annotation(2, tr, "correct")
    assert ok["wrong_field"] is None
    assert ok["values"] == {k: round(tr[k]) for k in ANN_FIELDS}
    for seed in range(20):
        trap = machine_annotation(seed, tr, "trap")
        diff = {k for k in ANN_FIELDS if trap["values"][k] != ok["values"][k]}
        assert diff == {trap["wrong_field"]}
        k = trap["wrong_field"]
        delta = abs(trap["values"][k] - ok["values"][k])
        lo = {"hr_bpm": 15}.get(k, 40)
        assert lo - 1 <= delta <= 121 and trap["values"][k] > 0
    assert machine_annotation(5, tr, "trap") == machine_annotation(5, tr, "trap")


def test_annotation_marks_undefined_values():
    tr = generate(4, rhythm="af")[4]
    assert "PR --- ms" in machine_annotation(4, tr, "correct")["text"]


def test_every_rhythm_meets_every_variant():
    seen = {(rhythm_for(s), variant_for(s)) for s in range(len(RHYTHMS) * len(VARIANTS))}
    assert len(seen) == len(RHYTHMS) * len(VARIANTS)


def test_row_overlap_6x2_rows_are_shorter():
    t = np.arange(0, 10, 0.001)
    sig = np.zeros((12, t.size))
    sig[0, (t > 1) & (t < 1.05)] = 1.7   # 17 mm up: fits a 3x4 row (19.2), not a 6x2 row (15)
    assert row_overlap(t, sig, 10.0, "3x4+II") == []
    assert row_overlap(t, sig, 10.0, "6x2+II") == ["I"]


def test_adjudication_causes():
    math = {"hr_bpm": 70.0, "pr_ms": 160.0, "qrs_ms": 90.0, "qt_ms": 400.0, "qtc_f_ms": 420.0}
    pix = {"hr_bpm": 70.0, "pr_ms": 160.0, "qrs_ms": 130.0, "qt_ms": 400.0, "qtc_f_ms": 420.0,
           "calibration": {"speed_mm_s": 25.0, "gain_mm_mv": 10.0, "layout": "3x4+II"}}
    meta = {"speed_mm_s": 25.0, "gain_mm_mv": 10.0, "layout": "3x4+II", "overlap_leads": []}
    assert adjudicate(math, pix, None, meta)["qrs_ms"]["cause"] == "digitisation"
    assert adjudicate(math, pix, None, {**meta, "overlap_leads": ["V2"]})["qrs_ms"]["cause"] == "rendering"
    bad = adjudicate(math, pix, None, {**meta, "gain_mm_mv": 20.0})
    assert bad["calibration"]["status"] == "disagree"
    assert all(bad[k]["status"] == "disagree" for k in PARAMS)
