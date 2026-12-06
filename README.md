# ECG-Measure Bench

Synthetic 12-lead ECG images with verified interval measurements, for testing whether
frontier vision models can *measure* an ECG. Innodata Frontier AI Hackathon 2026, Track 2.

Status: **Step 3 done** — frozen dataset v1 (1,500 ECGs): 9 rhythms, QTc bands, print variants, signal noise,
phone photos; question tiers T1-T7, abstention items, prior baseline and control sets.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                              # 275 tests: coherence, rhythms, print knobs, noise, photos, question factory, scoring
```

## Generate and verify

```bash
python -m scripts.generate --n 30 --out data/sample --workers 8    # small tracked sample
python -m scripts.generate --n 1500 --out data/v1 --workers 8      # frozen dataset v1 (~40 min; images not in git)
```

For each ECG this samples parameters, synthesises 12 coherent leads, renders the paper
four times (base settings; a phone-photo version of the base printout at severity 1-3,
verified after undoing its stored geometry or else on the clean base; a signal-noise version: baseline wander, mains hum, muscle
noise, electrode motion or a mix at severity 1-3, verified on the clean base; and one variant: 50 mm/s, 5 or 20 mm/mV, 150/200 dpi, green/blue/gray
grid, 6x2 layout, or a printed machine measurement line that is correct or a trap),
re-measures every image with the pixel pipeline, and adjudicates math vs pixel truth per
parameter. Only verified measurements become questions.

Questions (`core/questions/factory.py`): T1 scale reading (speed, gain), T2 rate, T3 PR/QRS/QT,
T4 QTc, T5 counting (QRS complexes, PVCs), T6 yes/no clinical thresholds (QTc > 470 / >= 500,
PR > 200, QRS >= 120, HR < 60 / > 100), T7 traps (a wrongly printed machine value). QTc is
drawn in normal / borderline / prolonged bands. Abstention items: PR without P waves (AF) or
varying (Mobitz I), blank-grid images, unreadable photos; ambiguous boundaries allow
abstaining. Every question carries `prior_guess` / `prior_solvable` (does the "normal ECG"
answer already score?). Control sets for blind (no image) and shuffled-image checks are
written to `controls/`.
Outputs: `images/`, `registry.jsonl` (one row per image: truth, settings, pixel values,
adjudication, split, clean twin), `questions.jsonl`, `controls/`, `MANIFEST.json`.

## Evaluate (uses your API key)

```bash
# put ANTHROPIC_API_KEY=... in .env (gitignored), or export it in your shell
# 1) smoke test: 10 questions, cheapest model
python -m scripts.evaluate --data data/v1 --models anthropic/claude-haiku-5-5 --limit 10 --budget 1
# 2) leaderboard: every model answers the same stratified core subset of the public split
python -m scripts.make_core --data data/v1                       # -> data/v1/core_v1.jsonl
python -m scripts.evaluate --data data/v1 --subset core_v1.jsonl --budget 20 --models anthropic/claude-haiku-5-5
# 3) results: leaderboard, dangerous failures, robustness, traps, abstention, calibration, paired tests
python -m scripts.analyze --data data/v1 && python -m scripts.export_dashboard --data data/v1
```

Each run writes `data/v1/runs/EXP-*/manifest.json`, `responses.jsonl` (raw reply,
normalised value, score) and `report.md` (per-measurement accuracy with seed-clustered
95% CIs, MAE, signed bias, non-answers). Replies are cached, so re-runs cost nothing.
`--budget` stops the run once reported spend passes the cap.

## Explorer and demo videos

```bash
python -m scripts.build_platform --data data/v1                  # platform/data.json + assets
python -m http.server 8765 --directory platform                  # open http://localhost:8765
python -m scripts.record_platform --out docs/demo/platform_demo.mp4   # narrated walkthrough (needs Chrome)
python -m scripts.make_video --data data/v1 --images data/sample      # narrated slide video
python -m scripts.record_platform --out docs/demo/platform_demo_short.mp4 --skip 4,9 --no-outro
python -m scripts.make_intro_video --data data/v1 --demo docs/demo/platform_demo_short.mp4   # < 3 min intro video
```

## Layout

```
core/signal/model.py     ECGSYN-style events + 3D dipole projection, truth, plausibility
core/render/paper.py     3x4+II / 6x2+II layouts, speed, gain, dpi, grid colour, annotations
core/verify/pixel.py     grid -> calibration -> trace -> signal -> delineation -> measures
core/verify/adjudicate.py  per-parameter gate (configs/tolerances.yaml)
core/questions/          question templates
core/eval/               runner (LiteLLM, single primary prompt), normaliser, scorer
scripts/                 generate.py, evaluate.py
```

## Measurement definitions

- Wave boundary: where the wave group's envelope in a lead crosses 10% of its peak in that lead.
- Global PR / QRS / QT: earliest onset and latest offset across leads where the wave is visible
  (P >= 0.05 mV, QRS >= 0.15 mV, T >= 0.08 mV); beats aligned on the lead II rhythm strip.
- HR from the mean RR of rhythm-strip beats; QTcF = QT / RR^(1/3), seconds.
