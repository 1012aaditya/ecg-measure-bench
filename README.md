# ECG-Measure Bench

**Can a vision model *measure* an ECG?** An automated factory of synthetic 12-lead ECG
images with exactly known intervals, measurement questions about them, and reference
answers verified without any language model.

Innodata Frontier AI Hackathon 2026 · Track 2 "Visual Task Factory".

| | |
| --- | --- |
| Live Explorer | https://1012aaditya.github.io/ecg-measure-bench/ |
| Benchmark download | [ecg_measure_bench_core_v1.zip](https://github.com/1012aaditya/ecg-measure-bench/releases/download/v1.0/ecg_measure_bench_core_v1.zip) (445 MB): the 1,301 leaderboard questions + controls, 1,262 images, verified answers, three models' raw replies |
| Demo video (2:45) | [ecg_measure_bench_intro.mp4](https://github.com/1012aaditya/ecg-measure-bench/releases/download/v1.0/ecg_measure_bench_intro.mp4) · [platform walkthrough](https://github.com/1012aaditya/ecg-measure-bench/releases/download/v1.0/platform_demo.mp4) · [all release files](https://github.com/1012aaditya/ecg-measure-bench/releases/tag/v1.0) |
| Prototype brief | [`docs/BRIEF.md`](docs/BRIEF.md) |
| Full results | [`data/v1/results/report.md`](data/v1/results/report.md) · [`summary.json`](data/v1/results/summary.json) |

## Why it matters

Before many common drugs are prescribed, a clinician measures the QT interval on a 12-lead
ECG; a prolonged corrected QT (QTc) can trigger a fatal arrhythmia. Vision models are
increasingly asked to read ECG images, but existing ECG benchmarks (ECGBench,
ECG-Reasoning-Benchmark) use real recordings labelled with diagnoses. Real ECGs have no
exact interval ground truth, so they cannot score a measurement, cannot control
difficulty, and do not test whether a model knows when a value cannot be measured. The
dangerous failure, a model that reports "normal" intervals from habit, is invisible to them.

## Headline results

Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 answered the same 1,301 stratified questions
from the public test split. Accuracy = within tolerance (rate 5 bpm or 5%, PR and QRS
20 ms, QT and QTc 40 ms; counts and scale exact).

| Measure | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
| --- | --- | --- | --- |
| Heart rate | 97% | 99% | 100% |
| PR interval | 78% | 90% | 88% |
| QRS duration | 82% | 80% | 69% |
| QT interval | 80% | 91% | 90% |
| **QTc** | **69%** | **80%** | **86%** |
| QTc where "normal" is wrong | 69% | 76% | 85% |
| Clean printout | 85% | 92% | 85% |
| Phone photo, severity 3 | 57% | 53% | 65% |
| All questions | 84% | 87% | 88% |

Clinically dangerous answers (Haiku / Sonnet / Opus):

- Prolonged QTc (≥ 480 ms) reported below 450 ms: 22% / 14% / 11%.
- PR reported in atrial fibrillation, where no P waves exist: 5 / 9 / 1 of 10; 13 of the 15 were exactly the textbook 160 ms.
- Wrong printed machine value copied instead of measured (94 trap items): 28% / 40% / 18%.
- Textbook-normal value given on an abnormal ECG: 25% / 25% / 19%.

Paired McNemar with Holm correction: Opus > Haiku (p = 0.002), Sonnet > Haiku (p = 0.02),
Opus vs Sonnet not distinguishable (p = 0.29). Total API spend ≈ $63.

## How it works

```
Generation ──► Verification ──► Benchmark factory ──► Evaluation ──► Research
3D dipole      generator truth   7 question tiers      one fixed      bootstrap CIs,
→ 12 leads,    + pixel re-       abstention items,     prompt,        McNemar + Holm,
9 rhythms,     measurement,      prior baseline,       normaliser,    ECE, failure
noise, print,  adjudication      controls, split       scorer, cache  attribution
photo damage
```

1. **Generate.** A 3D cardiac dipole is projected onto electrode potentials, so Einthoven's
   law (II = I + III) holds exactly. Nine rhythm families; QTc drawn in normal / borderline /
   prolonged bands.
2. **Print.** 25 or 50 mm/s, 5/10/20 mm/mV, 150–300 dpi, four grid colours, 3x4+II or 6x2+II
   layouts, optional machine measurement line that is correct or deliberately wrong (trap).
3. **Degrade.** Signal noise per electrode (wander, mains hum, EMG, electrode motion) and
   phone-photo damage (rotation, perspective, curl, shadow, blur, JPEG), severity 1–3.
4. **Re-measure.** A classical computer-vision pipeline reads grid scale, calibration pulse,
   layout, trace and wave boundaries from the pixels (10% of each wave's peak, same rule as
   the generator).
5. **Adjudicate.** A question exists only if generator and pixels agree (HR 2 bpm, PR and QRS
   10 ms, QT and QTc 20 ms). Disagreements are recorded with a cause, never silently dropped.
6. **Ask.** T1 scale, T2 rate, T3 intervals, T4 QTc, T5 counts, T6 yes/no clinical cut-offs,
   T7 traps; plus abstention items (PR without P waves, blank grids, unreadable photos).

**No language model ever writes or checks a reference answer.**

Frozen dataset v1: 1,500 ECGs, 6,090 images, 44,745 questions, split by ECG identity
(70% public test / 15% private test / 15% dev). Clean-image generator–pixel agreement
99%, ≥ 89% for every rhythm and print variant. Every question carries a prior-baseline
flag (would textbook-normal values already score?), and no-image and shuffled-image control
sets are prepared. The v1 images (2.0 GB) are not in git; they rebuild exactly from code
and are checked against [`data/v1/MANIFEST.json`](data/v1/MANIFEST.json). A tracked 30-ECG
sample is in [`data/sample/`](data/sample/).

## Reproduce (no API key needed)

```bash
git clone https://github.com/1012aaditya/ecg-measure-bench && cd ecg-measure-bench
python3.11 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                                 # 278 tests
python -m scripts.generate --n 30 --out data/sample --workers 8   # rebuilds the tracked sample + agreement table
```

Full dataset (~40 min, 2.0 GB): `python -m scripts.generate --n 1500 --out data/v1 --workers 8`.
Its checksums must match `data/v1/MANIFEST.json`.

## Evaluate a model (uses your API key)

```bash
# put ANTHROPIC_API_KEY=... in .env (gitignored), or export it in your shell
python -m scripts.evaluate --data data/v1 --models anthropic/claude-haiku-5-5 --limit 10 --budget 1   # smoke test
python -m scripts.evaluate --data data/v1 --subset core_v1.jsonl --budget 20 --models anthropic/claude-haiku-5-5
python -m scripts.analyze --data data/v1 && python -m scripts.export_dashboard --data data/v1
```

To score a model on the leaderboard set without building v1, unzip the
[benchmark download](https://github.com/1012aaditya/ecg-measure-bench/releases/download/v1.0/ecg_measure_bench_core_v1.zip)
and pass the folder: `python -m scripts.evaluate --data ecg_measure_bench_core_v1 --subset core_v1.jsonl --models ... --budget 20`
(the zip is built by `python -m scripts.package_core`; all items are from the public test split).

Models are called through LiteLLM, so any provider it supports can be added. Each run
writes `data/v1/runs/EXP-*/manifest.json` (all module versions, model ids, decoding, git
commit), `responses.jsonl` and `report.md`. Replies are cached; `--budget` stops a run
once spend passes the cap.

## Explorer and videos

```bash
python -m scripts.build_platform --data data/v1                  # platform/data.json + assets
python -m http.server 8765 --directory platform                  # open http://localhost:8765
python -m scripts.record_platform --out docs/demo/platform_demo_short.mp4 --skip 4,9 --no-outro
python -m scripts.make_intro_video --data data/v1 --demo docs/demo/platform_demo_short.mp4
```

## Repository map

| Path | Role |
| --- | --- |
| `core/signal/model.py` | Generator: per-beat events, 3D dipole, lead matrix, truth, plausibility rules |
| `core/signal/noise.py` | Electrode-level noise (wander, hum, EMG, motion, mixed), SNR |
| `core/render/paper.py` | Renderer: speed, gain, dpi, grid colour, layouts, machine annotations |
| `core/render/degrade.py` | Phone-photo degradation with stored homography |
| `core/verify/pixel.py` | Pixel truth: grid → calibration → trace → conditioning → delineation |
| `core/verify/adjudicate.py` | Generator vs pixel gate (`configs/tolerances.yaml`), causes |
| `core/questions/` | Templates, factory (T1–T7, abstention, prior baseline), controls, manifest |
| `core/eval/` | Runner (LiteLLM, one primary prompt, cache), normaliser, scorer |
| `scripts/` | generate, build_questions, make_core, evaluate, analyze, export_dashboard, build_platform, videos |
| `platform/index.html` | Explorer web app |
| `tests/` | 278 tests: lead coherence, rhythms, print knobs, noise, photos, factory, scoring |

## Measurement definitions

- Wave boundary: where the wave group's envelope in a lead crosses 10% of its peak in that lead.
- Global PR / QRS / QT: earliest onset and latest offset across leads where the wave is visible
  (P ≥ 0.05 mV, QRS ≥ 0.15 mV, T ≥ 0.08 mV); beats aligned on the lead II rhythm strip,
  median over sinus beats.
- HR = 60 / mean RR of rhythm-strip beats; QTcF = QT / RR^(1/3) (seconds).

## Limits and next steps

ECGs are synthetic, so transfer to real recordings is future work. Some failure rates rest
on few items. Photos are verified with their stored geometry. Next: run the blind and
shuffled-image controls, a separate prompt experiment, a human audit by two blind
reviewers on ~150 images, other model families, and publication of dataset v1.
