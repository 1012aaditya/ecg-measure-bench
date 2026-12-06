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


def test_runner_sends_no_sampling_params_and_room_for_thinking():
    import inspect
    from core.eval import runner
    src = inspect.getsource(runner.call_model)
    assert "temperature" not in src.replace("# ", "")      # 5.5 models reject sampling params
    assert runner.MAX_TOKENS >= 4000                        # thinking tokens count toward max_tokens


def test_load_dotenv_does_not_override(tmp_path, monkeypatch):
    from core.eval.runner import load_dotenv
    p = tmp_path / ".env"
    p.write_text('# comment\nexport FOO_TEST_KEY="abc"\nBAR_TEST_KEY=1\n')
    monkeypatch.setenv("BAR_TEST_KEY", "keep")
    monkeypatch.delenv("FOO_TEST_KEY", raising=False)
    load_dotenv(str(p))
    import os
    assert os.environ["FOO_TEST_KEY"] == "abc" and os.environ["BAR_TEST_KEY"] == "keep"


def test_core_subset_is_stratified_and_deterministic():
    from scripts.make_core import build_core, stratum
    qs = []
    for i in range(40):
        for rh in ("af", "pvc"):
            qs.append({"qid": f"{rh}{i}", "split": "public_test", "variant": "base", "tier": "T3", "param": "qt_ms",
                       "rhythm": rh, "answer": 400.0, "abstain_expected": False, "abstain_ok": False, "image_id": f"{rh}{i}_img"})
    a, b = build_core(qs), build_core(qs)
    assert a == b and len(a) == 16                              # 8 per rhythm x measurement
    assert {r["stratum"] for r in a[:2]} == {"base_numeric|af|qt_ms", "base_numeric|pvc|qt_ms"}   # interleaved
    assert stratum({**qs[0], "split": "dev"}) == "base_numeric|af|qt_ms"
