# ECG-Measure Bench

Synthetic 12-lead ECG images with verified interval measurements, for testing whether
frontier vision models can *measure* an ECG. Innodata Frontier AI Hackathon 2026, Track 2.

Status: **Step 2b** — 9 rhythm families (sinus brady/tachy/arrhythmia, AF, PVCs, 1st-degree AVB,
Mobitz I, BBB), clean images, 5 global measurements (HR, PR, QRS, QT, QTcF), Claude models via LiteLLM.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                              # 189 tests: lead coherence, Fridericia, per-beat model, 9 rhythms, pixel per rhythm, normaliser
```

## Generate and verify

```bash
python -m scripts.generate --n 30 --out data/v1      # all 9 rhythms; --rhythms normal_sinus for Step 1 style
```

For each ECG this samples parameters, synthesises 12 coherent leads, renders the paper,
re-measures the image with the pixel pipeline, and adjudicates math vs pixel truth per
parameter. Only agreed measurements become questions.
Outputs: `data/v1/images/`, `registry.jsonl` (every sample, its truth, pixel values,
adjudication, split), `questions.jsonl`.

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
core/render/paper.py     3x4 + lead II rhythm strip, grid, calibration pulse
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
