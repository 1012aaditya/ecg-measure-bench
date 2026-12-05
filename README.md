# ECG-Measure Bench

Synthetic 12-lead ECG images with verified interval measurements, for testing whether
frontier vision models can *measure* an ECG. Innodata Frontier AI Hackathon 2026, Track 2.

Status: **Step 2 done** — 9 rhythm families, print variants (speed, gain, DPI, grid colour, 6x2,
machine-annotation traps), signal noise, phone-photo degradation, 5 global measurements.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                              # 263 tests: coherence, Fridericia, per-beat model, 9 rhythms, print knobs, noise, photos, normaliser
```

## Generate and verify

```bash
python -m scripts.generate --n 30 --out data/v1      # all 9 rhythms; --rhythms normal_sinus for Step 1 style
```

For each ECG this samples parameters, synthesises 12 coherent leads, renders the paper
four times (base settings; a phone-photo version of the base printout at severity 1-3,
verified after undoing its stored geometry or else on the clean base; a signal-noise version: baseline wander, mains hum, muscle
noise, electrode motion or a mix at severity 1-3, verified on the clean base; and one variant: 50 mm/s, 5 or 20 mm/mV, 150/200 dpi, green/blue/gray
grid, 6x2 layout, or a printed machine measurement line that is correct or a trap),
re-measures every image with the pixel pipeline, and adjudicates math vs pixel truth per
parameter. Only agreed measurements become questions.
Outputs: `data/v1/images/`, `registry.jsonl` (one row per image: truth, settings, pixel
values, adjudication, split, clean twin), `questions.jsonl`.

## Evaluate (uses your API key)

```bash
export ANTHROPIC_API_KEY=sk-ant-...                    # Windows PowerShell: $env:ANTHROPIC_API_KEY="..."
# 1) smoke test: 10 questions, cheapest model
python -m scripts.evaluate --data data/v1 --models anthropic/claude-haiku-5-5 --limit 10 --budget 1
# 2) full public split, three models
python -m scripts.evaluate --data data/v1 --budget 15 \
  --models anthropic/claude-haiku-5-5,anthropic/claude-sonnet-5-5,anthropic/claude-opus-5-5
```

Each run writes `data/v1/runs/EXP-*/manifest.json`, `responses.jsonl` (raw reply,
normalised value, score) and `report.md` (per-measurement accuracy with seed-clustered
95% CIs, MAE, signed bias, non-answers). Replies are cached, so re-runs cost nothing.
`--budget` stops the run once reported spend passes the cap.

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
