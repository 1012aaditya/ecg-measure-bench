# ECG-Measure Bench — 3-minute demo video script

Target length 3:00. Screen recording + voice-over. Record at 1920x1080; zoom into
images where noted. Numbers in [brackets] are filled from `data/v1/results/summary.json`
after the leaderboard runs (the results page shows them too).

---

## 0:00–0:20 — The problem (hook)

**On screen:** a clean 12-lead printout (`data/sample/images/ecg_000005_base.png`), then
zoom on the lead II rhythm strip.

**Say:**
"Before a doctor prescribes one of hundreds of common drugs, someone has to *measure*
the QT interval on an ECG. If a vision model reads 'normal' from habit instead of from
the trace, a patient with a dangerous long QT gets the drug. Existing ECG benchmarks ask
for diagnoses on real ECGs. Nobody tests whether a model can actually measure one,
because real ECGs don't come with exact answers."

## 0:20–0:55 — The factory (how the data is made)

**On screen:** quick cuts, 3–4 s each:
1. `core/signal/model.py` scrolled to `lead_matrix` (3D heart dipole → 12 leads).
2. A grid of rhythms: AF, Mobitz I, PVC, LBBB (from `data/sample/images/*_base.png`).
3. The same ECG as print variants: 50 mm/s, 20 mm/mV, 6x2, green grid, trap annotation.
4. The same ECG with noise (wander, hum) and as a phone photo (s1 → s3).

**Say:**
"We generate synthetic 12-lead ECGs from a 3D model of the heart, so every interval is
known exactly — and the leads obey Einthoven's law, like a real heart. Nine rhythms,
from normal to atrial fibrillation and heart block. Each ECG is printed in different
ways, given signal noise, and photographed like a phone shot. Fifteen hundred ECGs,
six thousand images, forty-five thousand questions."

## 0:55–1:25 — Verification (why the answers are right)

**On screen:** terminal running
`python -m scripts.generate --n 9 --out /tmp/demo --workers 8`
then the agreement table scrolling; then `data/v1/MANIFEST.json`.

**Say:**
"No language model ever writes an answer key. The generator knows the truth, and an
independent classical computer-vision pipeline re-measures every printed image from its
pixels. A question exists only if the two agree — about 99 percent on clean images.
When they disagree, we record why: rendering, digitisation, or a genuinely ambiguous
boundary. Questions where the right answer is 'this can't be measured' — no P waves in
AF, a blank grid, an unreadable photo — test whether a model knows when to stop."

## 1:25–2:30 — Results (the headline)

**On screen:** the results page — leaderboard first, then the "dangerous failures"
panel, then robustness curves, then traps.

**Say (fill numbers):**
"We tested three Claude models on the same [N] questions.
- Rate is easy: [x]% for the best model.
- Intervals are hard: QT accuracy [x]%, PR [x]%.
- On ECGs with a dangerously long QTc, models answered 'not prolonged' [x]% of the time.
- In atrial fibrillation there are no P waves, yet models reported a PR interval [x]% of
  the time — usually exactly 160 ms, the textbook normal.
- When the machine printout carried a wrong QTc, models copied it [x]% of the time
  instead of measuring.
- Accuracy falls from [x]% on clean images to [x]% on heavy phone photos.
Every number comes with a confidence interval over whole ECGs, and model differences are
paired tests on identical questions."

## 2:30–2:50 — Why it holds up

**On screen:** `controls/` folder, prior-baseline column on the leaderboard, test run
(`pytest -q` → 280+ passed).

**Say:**
"We check the benchmark itself: a 'normal ECG' guess already scores on many easy items,
so we report accuracy on the items it gets wrong. Blind and shuffled-image controls
check that questions can't be answered without looking. Everything is seeded and
reproducible — we rebuilt the whole dataset from code and matched every checksum."

## 2:50–3:00 — Close

**On screen:** title card: *ECG-Measure Bench — can vision models measure an ECG?*
+ repo / dataset link.

**Say:**
"ECG-Measure Bench: verified measurements, controllable difficulty, and failures that
matter clinically."

---

### Recording checklist
- [ ] Results page open in a browser tab, zoom 110%.
- [ ] Terminal with large font (18 pt), `.venv` active, `.env` NOT visible on screen.
- [ ] Image viewer with the 4 rhythm images and the variant row pre-arranged.
- [ ] Rotate the API key after recording if it ever appeared on screen.
