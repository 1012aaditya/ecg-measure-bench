# CLAUDE.md — ECG-Measure Bench

Context for Claude Code. Read this fully before changing anything.

## What this is

Entry for the **Innodata Frontier AI Hackathon 2026, Track 2 "Visual Task Factory"**.
The brief: build an automated pipeline that generates synthetic images, questions about
them, and verifiable reference answers; explain the real-world application and why errors
matter; validate answers independently of the model being evaluated; evaluate frontier
multimodal models and analyse their strengths and weaknesses.

Our entry: **synthetic 12-lead ECG printouts with exactly known intervals**, testing whether
frontier vision models can *measure* an ECG (HR, PR, QRS, QT, QTc) rather than guess a
diagnosis. Why it matters: QTc decides whether QT-prolonging drugs are safe; a model that
reports "normal intervals" from priors instead of reading the trace is the dangerous failure.
Gap: existing ECG benchmarks (ECGBench, ECG-Reasoning-Benchmark) use real ECGs with
diagnosis labels; none tests exact measurement against controllable ground truth.

Owner: Aadi (VIT Vellore). Prefers terse replies and immediate execution over explanation.
Full design doc (source of the decisions below): https://claude.ai/artifact/45pfo6dgGrAHhG2VfdcCxL
If this file and the doc disagree, **this file wins** (it reflects what was actually built).

## Current status (Step 1 slice — DONE)

- Normal sinus rhythm only, clean images, 25 mm/s, 10 mm/mV, 3x4 + lead II rhythm strip.
- 30 ECGs generated in `data/v1`: 147 questions; math-vs-pixel agreement 98%
  (HR 100%, PR 93%, QRS 97%, QT 100%, QTcF 100%; mean gaps < 3 ms).
- 27 tests pass (`pytest -q`).
- Eval runner written but **not yet run against a real API** (needs ANTHROPIC_API_KEY).

## Commands

```bash
pip install -r requirements.txt
pytest -q
python -m scripts.generate --n 30 --out data/v1
python -m scripts.evaluate --data data/v1 --models anthropic/claude-haiku-5-5 --limit 10 --budget 1
```

## Budget rules (hard)

- Only API available: **Anthropic, $100 total**. Leaderboard = Claude models
  (`anthropic/claude-haiku-5-5`, `anthropic/claude-sonnet-5-5`, `anthropic/claude-opus-5-5`)
  until other keys exist. Optional later: Gemini free tier, open-weight Qwen3-VL.
- Always run a `--limit 10` smoke test before any full run. Always pass `--budget`.
- Never delete `data/*/cache/` — cached replies make re-runs free.

## Architecture (frozen: five engines)

1. **Generation**: ECGSYN-style events -> 3D dipole projection (12 leads) -> signal noise
   (Step 2) -> renderer -> image degradation (Step 2, image only).
2. **Verification**: math truth + pixel truth (+ human audit of interpretability) -> adjudication.
3. **Benchmark factory**: dataset registry -> question generation -> task validity -> split.
4. **Evaluation**: experiment manager (manifest) -> model runner -> normaliser -> scorer ->
   failure attribution.
5. **Research**: model results + human baseline results -> statistical comparison ->
   abstention analysis -> robustness + calibration -> per-measurement leaderboard -> reports.

## Code map

| Path | Role |
| --- | --- |
| `core/signal/model.py` | Generator, lead matrix, truth, plausibility checks |
| `core/render/paper.py` | Renderer + `LAYOUT` template (the only thing pixel code may import from rendering) |
| `core/verify/pixel.py` | Pixel truth: grid -> calibration -> trace -> signal -> delineation -> measures |
| `core/verify/adjudicate.py` | Per-parameter gate using `configs/tolerances.yaml` |
| `core/questions/templates.py` | Question templates (only adjudicated-agree params become questions) |
| `core/eval/runner.py` | LiteLLM call, single primary prompt, disk cache |
| `core/eval/normalize.py` | Raw reply -> value (units, ranges, abstain, refuse, unparseable) |
| `core/eval/score.py` | Tolerance scoring, seed-clustered bootstrap CI |
| `scripts/generate.py` | Generate + render + verify + questions -> `registry.jsonl`, `questions.jsonl` |
| `scripts/evaluate.py` | Run models, write `runs/EXP-*/manifest.json`, `responses.jsonl`, `report.md` |

## Non-negotiable decisions

1. **No language model ever sets or checks a reference answer.** Truth = generator (math)
   confirmed by the pixel pipeline (classical CV). Humans audit interpretability only.
2. **Coherent leads.** Limb leads come from electrode potentials (RA, LA, LL), so
   II = I + III and aVR + aVL + aVF = 0 exactly; tests enforce it. Do NOT use NeuroKit2's
   `ecg_simulate(method="multileads")`: it rescales one trace per lead with a fixed 12x5
   table, gives identical timing in all leads and breaks Einthoven's law.
3. **QT/QTc.** QTc is sampled first; QT = QTc x RR^(1/3) (Fridericia, seconds). Bazett also
   stored. Reject an ECG if QTcF outside 330-600 ms, QT > 60% of RR, or T ends < 80 ms before
   the next P onset. (60% and 80 ms are our chosen thresholds, tune if needed.)
4. **Boundary rule = 10% of the wave group's own peak in that lead** (not 5%: at 300 dpi a
   5% P-wave threshold is below one pixel). Same rule in generator truth and pixel delineator.
   The pixel delineator is our own threshold scanner, not NeuroKit2 DWT, because DWT uses
   different boundary definitions; NeuroKit2 may be added later only as a cross-check.
5. **Lead visibility for global measures**: P >= 0.05 mV, QRS >= 0.15 mV, T >= 0.08 mV.
6. **Measurement scopes**: global (default; earliest onset / latest offset across visible
   leads, beats aligned on the lead II rhythm strip, median over sinus beats), lead-specific,
   beat-specific. Every question records its scope. T end differs by lead (two-component T).
7. **Adjudication tolerances (math vs pixel)**: HR 2 bpm, PR 10, QRS 10, QT 20, QTc 20 ms.
   **Scoring tolerances (model vs reference)**: HR max(5 bpm, 5%), PR 20, QRS 20, QT 40, QTc 40 ms.
   Disagreements are never silently dropped: record cause = rendering | digitisation |
   ambiguous_boundary. Ambiguous-boundary items feed the abstention set.
8. **Split by ECG identity** (seed), 70% public_test / 15% private_test / 15% dev. Every
   variant of one ECG (noise, photo, trap twin, layout) stays in its seed's split.
9. **One primary prompt** for the leaderboard (`core/eval/runner.py`, PROMPT_VERSION).
   Prompt variants (answer-only, step-by-step, guided) are a separate experiment with
   `run_type: prompt_experiment`, never merged into the leaderboard.
10. **Confidence** is optional self-report only; evaluate its calibration separately; never
    use it in accuracy metrics. Answers carry `measurable` true/false; abstaining is allowed.
11. **Statistics**: all models answer the identical item set (missing = wrong); paired tests
    (McNemar accuracy, Wilcoxon error); bootstrap CIs resample whole ECG seeds; Holm correction.
12. **Leaderboard is per measurement** (HR, PR, QRS, QT, QTc, counting, thresholds, traps);
    an overall score is shown last and never used for the headline claim.
13. **Every run writes a manifest** (experiment_id, run_type, dataset/generator/renderer/
    degrader/prompt/normaliser versions, model ids, decoding, split, git commit); every
    response row stores seed and image_hash. Bump a version string whenever its module's
    output changes.
14. **Failure attribution needs evidence**; otherwise label "uncertain". Categories and
    evidence: invalid response (refused/unparseable/impossible value); scale interpretation
    (answer ~ truth x 2 or x 0.5 on 50 mm/s or gain-changed image AND correct on clean twin);
    annotation dependence (answer ~ printed wrong value AND correct on twin without
    annotation); noise sensitivity (correct on clean twin, wrong on noisier/degraded one);
    waveform boundary (off by 1-3 small boxes, rate/scale right, boundary adjudicated clear);
    uncertain/ambiguous (ambiguous-boundary item or no rule satisfied).
15. Signal noise acts on the signal; photo degradation acts on the image only. Two separate
    difficulty axes.

## Conventions

- Python 3.11, numpy/scipy/matplotlib, no notebooks in the pipeline. Pure functions, seeds
  passed explicitly, `np.random.default_rng(seed)` only.
- Keep `pytest -q` green. Add a test for every new generator feature (coherence, ranges,
  reproducibility) and every new normaliser rule.
- After changing the generator, renderer or pixel pipeline, re-run
  `python -m scripts.generate --n 30` and report the agreement table. Agreement must stay
  >= 80% per parameter on clean images; investigate drops before moving on.
- Pixel code may use `LAYOUT` (format template) but must measure px/mm, gain and paper speed
  from the image. Never read renderer settings or truth inside `core/verify/pixel.py`.

## Roadmap

**Step 2 — widen generation (next)**
- Rhythms: sinus brady/tachy (40-160 bpm), sinus arrhythmia, AF (irregular RR, no P,
  fibrillatory baseline), PVCs (wide, no P; excluded from QTc), 1st-degree AVB (PR > 200),
  Mobitz I (lengthening PR, dropped QRS), BBB (QRS >= 120). Sample abnormal bands evenly.
- Signal noise: baseline wander, 50 Hz hum, EMG, electrode motion; own seed; SNR logged.
- Renderer knobs: 50 mm/s, 5/20 mm/mV, grid colours, DPI 100-300, 6x2 layout, printed
  machine annotation (correct or deliberately wrong = trap) with clean twins.
- Degradation (image only, Augraphy + OpenCV): warp, rotation <= 8 deg, curl, shadow, blur,
  JPEG, grid fade, crop; severity 0-3; store transform matrix; pixel pipeline undoes it.
  If digitisation fails on heavy photos, verify on the clean twin and reuse its truth.
- Adjudication causes for rendering (clipping, lead overlap) vs digitisation.

**Step 3 — benchmark factory**: tiers T1-T7 (scale reading, rate, intervals, QTc, counting,
thresholds, traps), task validity (blind-model check, prior-baseline check, shuffled-image
check), abstention labels (unreadable, blank grid), ~1,500 ECGs, freeze dataset v1.

**Step 4 — human audit** (parallel): >= 2 blind reviewers, ~150 stratified images;
interpretability labels + caliper measurements; kappa / ICC. Export a review sheet.

**Step 5 — evaluation**: smoke 200 items, fix normaliser, full leaderboard, controls
(no image, blank grid, signal-as-text, shuffled image), prompt experiment separately.

**Step 6 — research + packaging**: stats engine, robustness curves, abstention/calibration,
failure attribution, per-measurement leaderboard with human baseline; web dashboard
(Next.js + FastAPI + Supabase, read-only on finished results); report, HF dataset card,
3-minute demo video, slides.
