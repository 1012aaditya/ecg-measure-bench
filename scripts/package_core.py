"""Package the leaderboard benchmark (core subset + controls + model replies) as one zip.

The zip is a self-contained data folder: unzip it and pass the folder to
`scripts/evaluate.py --data <folder> --subset core_v1.jsonl`. It holds only public_test
items; the private_test split is never packaged.

Usage: python -m scripts.package_core --data data/v1 --out dist/ecg_measure_bench_core_v1.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

README = """# ECG-Measure Bench: leaderboard set (core v1)

The exact items Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 were scored on.
Code, method and full results: https://github.com/1012aaditya/ecg-measure-bench

## Contents

| Path | What |
| --- | --- |
| `core_v1.jsonl` | The 1,301 leaderboard question ids (qid, stratum) |
| `questions.jsonl` | Every packaged question: text, verified answer, unit, tier, tolerance inputs, abstention flags, prior baseline |
| `registry.jsonl` | One row per image: generator truth, pixel measurement, adjudication, render / noise / photo settings, split, clean twin |
| `images/` | The ECG images (PNG printouts, JPG phone photos) |
| `controls/` | No-image and shuffled-image control sets (their questions and images are included) |
| `leaderboard_responses/` | Raw replies, normalised values and scores for the three Claude models |
| `MANIFEST.json` | Dataset v1 manifest (versions, counts, checksums of the full dataset) |
| `CHECKSUMS.sha256` | sha256 of every file in this package |

All items come from the public_test split. Reference answers were set by the signal
generator and confirmed by a classical pixel-measurement pipeline; no language model
wrote or checked any answer.

## Score a model

```bash
git clone https://github.com/1012aaditya/ecg-measure-bench && cd ecg-measure-bench
pip install -r requirements.txt
# put ANTHROPIC_API_KEY=... in .env (any LiteLLM provider works)
python -m scripts.evaluate --data /path/to/ecg_measure_bench_core_v1 --subset core_v1.jsonl \\
    --models anthropic/claude-haiku-5-5 --limit 10 --budget 1       # smoke test
python -m scripts.evaluate --data /path/to/ecg_measure_bench_core_v1 --subset core_v1.jsonl \\
    --models anthropic/claude-haiku-5-5 --budget 20
```

Scoring tolerances: heart rate 5 bpm or 5%, PR and QRS 20 ms, QT and QTc 40 ms; counts,
paper speed, gain and yes/no exact. Abstention items are correct only if the model says
the value cannot be measured.
"""


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--out", default="dist/ecg_measure_bench_core_v1.zip")
    a = ap.parse_args()
    d, out = Path(a.data), Path(a.out)
    root = out.stem

    core = [json.loads(l) for l in (d / "core_v1.jsonl").read_text().splitlines() if l]
    controls = {p.name: [json.loads(l) for l in p.read_text().splitlines() if l] for p in sorted((d / "controls").glob("*.jsonl"))}
    want_q = {c["qid"] for c in core} | {c["qid"] for rows in controls.values() for c in rows}

    qs = [q for q in map(json.loads, (d / "questions.jsonl").read_text().splitlines()) if q["qid"] in want_q]
    assert {q["qid"] for q in qs} == want_q, "questions missing from questions.jsonl"
    assert all(q["split"] == "public_test" for q in qs if "split" in q), "non-public item in package"
    want_img = {q["image_id"] for q in qs} | {c["shown_image_id"] for c in controls.get("shuffled_image.jsonl", [])}
    reg = [r for r in map(json.loads, (d / "registry.jsonl").read_text().splitlines()) if r["image_id"] in want_img]
    assert {r["image_id"] for r in reg} == want_img, "images missing from registry"
    assert all(r["split"] == "public_test" for r in reg), "non-public image in package"

    runs = {}
    for run in sorted((d / "runs").glob("EXP-*")):
        rows = (run / "responses.jsonl").read_text().splitlines()
        if rows:
            model = json.loads(rows[0])["model"].split("/")[-1]
            runs[f"leaderboard_responses/{model}.jsonl"] = run / "responses.jsonl"

    files: dict[str, bytes | Path] = {
        "README.md": README.encode(),
        "core_v1.jsonl": d / "core_v1.jsonl",
        "questions.jsonl": ("\n".join(json.dumps(q) for q in qs) + "\n").encode(),
        "registry.jsonl": ("\n".join(json.dumps(r) for r in reg) + "\n").encode(),
        "MANIFEST.json": d / "MANIFEST.json",
        **{f"controls/{n}": d / "controls" / n for n in controls},
        **runs,
        **{r["image"]: d / r["image"] for r in reg},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    sums = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name, src in files.items():
            data = src if isinstance(src, bytes) else src.read_bytes()
            ctype = zipfile.ZIP_STORED if name.endswith((".png", ".jpg")) else zipfile.ZIP_DEFLATED
            z.writestr(f"{root}/{name}", data, compress_type=ctype)
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
        z.writestr(f"{root}/CHECKSUMS.sha256", "\n".join(sums) + "\n")
    print(f"{out}: {len(core)} core questions, {len(qs)} questions in total, {len(reg)} images, "
          f"{len(runs)} model runs, {out.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
