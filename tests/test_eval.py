from core.eval.normalize import normalize
from core.eval.score import score_item


def test_seconds_to_ms():
    n = normalize('x {"value": 0.38, "unit": "s", "measurable": true, "confidence": 70}', "ms")
    assert n["value"] == 380 and n["status"] == "answered"


def test_range_midpoint():
    n = normalize('{"value": "360-400", "unit": "ms", "measurable": true}', "ms")
    assert n["value"] == 380


def test_abstain_and_refuse():
    assert normalize('{"value": null, "unit": "ms", "measurable": false}', "ms")["status"] == "abstained"
    assert normalize("I cannot interpret medical images.", "ms")["status"] == "refused"
    assert normalize("no idea", "ms")["status"] == "unparseable"


def test_hr_tolerance():
    assert score_item("hr_bpm", 120, {"status": "answered", "value": 126})["correct"]  # 5% of 120 = 6
    assert not score_item("qrs_ms", 90, {"status": "answered", "value": 115})["correct"]
