"""Per-beat generator (Step 2a): structure, per-beat coherence, and a regression
check that Step 1 normal-sinus truth is unchanged by the refactor."""
import json
from pathlib import Path

import numpy as np
import pytest

from core.signal.model import (LEADS, Beat, beat_anchors, build_beats, generate,
                               sample_params, synthesize, truth, lead_matrix)
from core.verify.adjudicate import adjudicate

IDX = {l: i for i, l in enumerate(LEADS)}
FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "truth_step1_seeds0-29.json").read_text())
KEYS = ["hr_bpm", "rr_s", "pr_ms", "qrs_ms", "qt_ms", "qtc_f_ms", "qtc_b_ms", "n_qrs_strip"]


@pytest.mark.parametrize("seed", range(30))
def test_step1_truth_unchanged(seed):
    ref = FIXTURE[str(seed)]
    p, _, _, beats, tr = generate(seed)
    assert p.seed == ref["param_seed"]
    assert len(beats) == ref["n_beats"]
    for k in KEYS:
        assert tr[k] == pytest.approx(ref["truth"][k], abs=1e-9), k
    for k, v in ref["truth"]["global_rel"].items():
        assert tr["global_rel"][k] == pytest.approx(v, abs=1e-9), k
    for lead in LEADS:
        for g, v in ref["truth"]["per_lead"][lead].items():
            got = tr["per_lead"][lead][g]
            if v is None:
                assert got is None
            else:
                for kk in ("on", "off", "peak_mv"):
                    assert got[kk] == pytest.approx(v[kk], abs=1e-9)


def test_beats_match_anchors():
    p = sample_params(5)
    anchors = beat_anchors(p)
    beats = build_beats(p, anchors)
    assert [b.anchor for b in beats] == pytest.approx(list(anchors))
    assert all(b.kind == "normal" and b.waves is p.waves for b in beats)


def test_per_beat_truth_rows():
    _, _, _, beats, tr = generate(2)
    assert len(tr["beats"]) == len(beats)
    rows = [b for b in tr["beats"] if b["kind"] == "normal"]
    assert np.median([b["qt_ms"] for b in rows]) == pytest.approx(tr["qt_ms"])


def _variant_beats(p, anchors):
    """A beat list mixing kinds, to check the model handles per-beat waves."""
    beats = build_beats(p, anchors)
    wide = [w.__class__(w.name, w.group, w.t * 1.8, w.sigma * 1.8, [2 * x for x in w.vec])
            for w in p.waves if w.group == "QRS"]
    beats[4] = Beat(beats[4].anchor, "pvc", wide + [w for w in p.waves if w.group == "T"])
    beats[7] = Beat(beats[7].anchor, "dropped", [w for w in p.waves if w.group == "P"])
    return beats


def test_mixed_beats_coherent_and_excluded():
    p = sample_params(11)
    anchors = beat_anchors(p)
    beats = _variant_beats(p, anchors)
    t, sig, _ = synthesize(p, beats=beats)
    # Einthoven / Goldberger hold for any beat mix (leads are dipole projections).
    assert np.allclose(sig[IDX["II"]], sig[IDX["I"]] + sig[IDX["III"]], atol=1e-9)
    assert np.allclose(sig[IDX["aVR"]] + sig[IDX["aVL"]] + sig[IDX["aVF"]], 0, atol=1e-9)
    tr = truth(p, beats)
    base = truth(p, build_beats(p, anchors))
    # Intervals come from normal beats only, so a PVC and a dropped beat do not move them.
    for k in ("pr_ms", "qrs_ms", "qt_ms"):
        assert tr[k] == pytest.approx(base[k])
    # The PVC's own QRS is wider than the normal beats'.
    pvc = next(b for b in tr["beats"] if b["kind"] == "pvc")
    assert pvc["pr_ms"] is None and pvc["qrs_ms"] > tr["qrs_ms"]
    # A dropped beat is not a ventricular beat: one fewer QRS on the strip.
    assert tr["n_qrs_strip"] == base["n_qrs_strip"] - 1


def test_adjudication_not_applicable_when_truth_missing():
    math = {"hr_bpm": 70.0, "pr_ms": None, "qrs_ms": 90.0, "qt_ms": 400.0, "qtc_f_ms": 420.0}
    pix = {"hr_bpm": 70.0, "pr_ms": 150.0, "qrs_ms": 91.0, "qt_ms": 401.0, "qtc_f_ms": 421.0}
    adj = adjudicate(math, pix)
    assert adj["pr_ms"]["status"] == "not_applicable"
    assert adj["qrs_ms"]["status"] == "agree"
