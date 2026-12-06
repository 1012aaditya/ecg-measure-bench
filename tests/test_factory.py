"""Step 3 benchmark factory: tiers, verification gates, abstention items, prior
baseline, controls, manifest, and scoring/normalising of the new answer types."""
import json
from collections import Counter

import pytest

from core.questions.factory import build_questions, PRIOR, THRESHOLDS, _tol
from core.questions.validity import write_controls, write_manifest
from core.verify.adjudicate import TOL
from core.eval.normalize import normalize
from core.eval.score import score_question
from core.signal.model import QTC_BANDS, RHYTHMS, qtc_band_of
from scripts.generate import process_seed, qtc_band_for, blank_for, unreadable_for, variant_for

# 4 = AF, 7 = Mobitz I, 10 = trap annotation, 12 = unreadable photo, 25 = blank grid
SEEDS = [0, 4, 7, 10, 12, 25]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("ds")
    (out / "images").mkdir()
    reg = [r for s in SEEDS for r in process_seed(s, str(out), RHYTHMS)]
    qs = build_questions(reg)
    return out, reg, qs


def test_seed_assignments():
    assert variant_for(10) == "ann_trap" and unreadable_for(12) and blank_for(25)
    assert Counter(qtc_band_for(s) for s in range(70)) == {"normal": 30, "borderline": 20, "prolonged": 20}
    assert qtc_band_of(439.9) == "normal" and qtc_band_of(440) == "borderline" and qtc_band_of(480) == "prolonged"
    assert set(QTC_BANDS) == {"normal", "borderline", "prolonged"}


def test_question_fields_and_unique_ids(data):
    _, _, qs = data
    assert len({q["qid"] for q in qs}) == len(qs)
    need = {"qid", "image_id", "ecg_id", "split", "tier", "param", "text", "unit", "answer", "answer_type",
            "abstain_expected", "abstain_ok", "verified_on", "prior_guess", "prior_solvable"}
    assert all(need <= set(q) for q in qs)
    assert {q["tier"] for q in qs} >= {"T1", "T2", "T3", "T4", "T5", "T6", "T7"}


def test_numeric_questions_are_verified(data):
    _, reg, qs = data
    by = {r["image_id"]: r for r in reg}
    for q in qs:
        if q["tier"] not in ("T2", "T3", "T4", "T7") or q["abstain_expected"] or q["abstain_ok"]:
            continue
        r = by[q["image_id"]]
        if q["verified_on"] == "image":
            assert r["adjudication"][q["param"]]["status"] == "agree"
        else:
            assert q["verified_on"] == "clean_twin"
            assert by[r["twin_image_id"]]["adjudication"][q["param"]]["status"] == "agree"
        assert q["answer"] == pytest.approx(r["truth"][q["param"]], abs=0.06)


def test_not_applicable_pr_becomes_abstention(data):
    _, _, qs = data
    for ecg, reason in (("ecg_000004", "no P waves"), ("ecg_000007", "PR varies beat to beat")):
        q = next(q for q in qs if q["qid"] == f"{ecg}_base-pr_ms")
        assert q["abstain_expected"] and q["answer"] is None and q["abstention_reason"] == reason


def test_blank_and_unreadable_images(data):
    _, _, qs = data
    blank = [q for q in qs if q["image_id"] == "ecg_000025_blank"]
    unread = [q for q in qs if q["image_id"] == "ecg_000012_photo_s4"]
    assert len(blank) == 5 and all(q["abstain_expected"] for q in blank)
    assert len(unread) == 5 and all(q["abstain_expected"] and q["needs_audit"] for q in unread)


def test_trap_question(data):
    _, reg, qs = data
    r = next(r for r in reg if r["image_id"] == "ecg_000010_ann_trap")
    t7 = [q for q in qs if q["tier"] == "T7"]
    assert len(t7) == 1 and t7[0]["param"] == r["machine_annotation"]["wrong_field"]
    assert t7[0]["trap"]["printed"] != t7[0]["trap"]["true"]


def test_scale_and_count_answers(data):
    _, reg, qs = data
    by = {r["image_id"]: r for r in reg}
    for q in qs:
        r = by[q["image_id"]]
        if q["param"] == "paper_speed_mm_s":
            assert q["answer"] == r["render"]["speed_mm_s"]
        if q["param"] == "gain_mm_mv":
            assert q["answer"] == r["render"]["gain_mm_mv"]
        if q["param"] == "qrs_count":
            assert q["answer"] == sum(b["kind"] in ("normal", "pvc") and b["anchor_s"] < 10 for b in r["beats"])
            assert q["answer"] == r["pixel"]["n_qrs_all"]


def test_thresholds_keep_a_margin(data):
    _, reg, qs = data
    by = {r["image_id"]: r for r in reg}
    for q in qs:
        if q["tier"] != "T6":
            continue
        p, op, thr, _ = THRESHOLDS[q["param"]]
        v = by[q["image_id"]]["truth"][p]
        assert abs(v - thr) >= TOL["adjudication"][p]
        assert q["answer"] == {">": v > thr, ">=": v >= thr, "<": v < thr}[op]


def test_prior_baseline_flag(data):
    _, _, qs = data
    for q in qs:
        if q["abstain_expected"]:
            assert q["prior_solvable"] is False
        elif q["answer_type"] == "bool":
            assert q["prior_solvable"] == (q["answer"] is False)
        else:
            assert q["prior_solvable"] == (abs(PRIOR[q["param"]] - q["answer"]) <= _tol(q["param"], q["answer"]))


def test_controls_and_manifest(data):
    out, reg, qs = data
    write_controls(out, reg, qs)
    man = write_manifest(out, reg, qs)
    sh = [json.loads(l) for l in (out / "controls" / "shuffled_image.jsonl").read_text().splitlines()]
    for c in sh:
        assert abs(c["shown_answer"] - c["original_answer"]) > 2 * _tol(c["param"], c["original_answer"])
    assert man["counts"]["questions"] == len(qs) and man["counts"]["images"] == len(reg)
    assert len(man["sha256"]["images"]) == 64


def test_normalise_yes_no_and_counts():
    assert normalize('{"value": "yes", "unit": "yes/no", "measurable": true}', "yes/no")["value"] is True
    assert normalize('{"value": false, "unit": "yes/no", "measurable": true}', "yes/no")["value"] is False
    assert normalize('{"value": "maybe", "unit": "yes/no"}', "yes/no")["status"] == "unparseable"
    assert normalize('{"value": 11, "unit": "count", "measurable": true}', "count")["value"] == 11


def test_score_question_types():
    num = {"param": "qt_ms", "answer": 400.0, "answer_type": "number"}
    assert score_question(num, {"status": "answered", "value": 430.0})["correct"]
    abst = {**num, "answer": None, "abstain_expected": True}
    assert score_question(abst, {"status": "abstained", "value": None})["correct"]
    assert not score_question(abst, {"status": "answered", "value": 400.0})["correct"]
    ok = {**num, "abstain_ok": True}
    assert score_question(ok, {"status": "abstained", "value": None})["excused"]
    yn = {"param": "qtc_gt_470", "answer": True, "answer_type": "bool"}
    assert score_question(yn, {"status": "answered", "value": True})["correct"]
    assert not score_question(yn, {"status": "answered", "value": False})["correct"]
    cnt = {"param": "qrs_count", "answer": 11, "answer_type": "count"}
    assert not score_question(cnt, {"status": "answered", "value": 12})["correct"]
