"""Step 2e image degradation: deterministic photos, a homography that really undoes
the geometry, the page (and its calibration pulses) kept in frame, and verification."""
import numpy as np
import pytest
import cv2

from core.signal.model import generate, RHYTHMS
from core.render.paper import render, row_baseline_mm, PULSE_X_MM, n_rows
from core.render.degrade import degrade, rectify, LEVELS
from core.verify.pixel import measure
from core.verify.adjudicate import adjudicate
from core.questions.templates import make_questions
from scripts.generate import photo_severity, rhythm_for


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("deg")
    _, t, sig, _, tr = generate(2, rhythm="normal_sinus")
    path = d / "base.png"
    meta = render(t, sig, path)
    return d, path, meta, tr


@pytest.mark.parametrize("sev", [1, 2, 3])
def test_deterministic(base, sev):
    d, path, _, _ = base
    m1 = degrade(str(path), str(d / f"a{sev}.jpg"), sev, 9)
    m2 = degrade(str(path), str(d / f"b{sev}.jpg"), sev, 9)
    assert m1 == m2
    assert np.array_equal(cv2.imread(str(d / f"a{sev}.jpg")), cv2.imread(str(d / f"b{sev}.jpg")))


def test_severity_scales_resolution(base):
    d, path, _, _ = base
    sizes = [degrade(str(path), str(d / f"s{s}.jpg"), s, 4)["size"][0] for s in (1, 2, 3)]
    assert sizes[0] > sizes[1] > sizes[2]
    assert [LEVELS[s]["dpi"] for s in (1, 2, 3)] == [220, 160, 100]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("sev", [1, 2, 3])
def test_pulses_stay_in_frame(base, seed, sev):
    d, path, _, _ = base
    m = degrade(str(path), str(d / "f.jpg"), sev, seed)
    H = np.asarray(m["homography"])
    ppm = 300 / 25.4
    pts = np.float32([[[PULSE_X_MM * ppm, row_baseline_mm(r) * ppm] for r in range(n_rows("3x4+II"))]])
    q = cv2.perspectiveTransform(pts, H)[0]
    w, h = m["size"]
    assert (q[:, 0] > 0).all() and (q[:, 0] < w).all() and (q[:, 1] > 0).all() and (q[:, 1] < h).all()


def test_homography_undoes_geometry(base):
    """Rectified severity-1 photo lines up with the clean image: ink within 1.5 px."""
    d, path, _, _ = base
    m = degrade(str(path), str(d / "r.jpg"), 1, 3)
    rect = rectify(cv2.imread(str(d / "r.jpg")), m["homography"], m["clean_size"])
    clean = cv2.imread(str(path))
    # compare ink positions (lighting and blur change grey levels, not geometry)
    a = (cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY) < 130).astype(np.float32)
    b = (cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY) < 150).astype(np.float32)
    (dx, dy), response = cv2.phaseCorrelate(a, b)
    assert abs(dx) < 1.5 and abs(dy) < 1.5 and response > 0.2


def test_mild_photo_measured_after_rectification(base):
    d, path, meta, tr = base
    m = degrade(str(path), str(d / "m.jpg"), 1, 1)
    pix = measure(str(d / "m.jpg"), {"homography": m["homography"], "clean_size": m["clean_size"]})
    adj = adjudicate(tr, pix, None, meta, None, m)
    assert adj["calibration"]["status"] == "agree"
    assert adj["hr_bpm"]["status"] == "agree"


def test_every_rhythm_meets_every_photo_severity():
    pairs = {(rhythm_for(s), photo_severity(s)) for s in range(len(RHYTHMS) * 3)}
    assert len(pairs) == len(RHYTHMS) * 3


def test_photo_questions_record_where_verified():
    ref = {"hr_bpm": 70.0, "pr_ms": 160.0, "qrs_ms": 90.0, "qt_ms": 400.0, "qtc_f_ms": 420.0}
    twin = {k: {"status": "agree"} for k in ref}
    own = {**twin, "qt_ms": {"status": "disagree", "cause": "digitisation"}}
    qs = {q["param"]: q for q in make_questions("e_photo_s2", "e", ref, own, "photo_s2", "e_base", twin)}
    assert qs["qt_ms"]["verified_on"] == "clean_twin" and qs["hr_bpm"]["verified_on"] == "image"
