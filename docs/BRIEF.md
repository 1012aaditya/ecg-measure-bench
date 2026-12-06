# ECG-Measure Bench: can a vision model measure an ECG?

## Problem

Before many common drugs are prescribed, a clinician measures the QT interval on a 12-lead ECG. A prolonged corrected QT (QTc) means the drug can trigger a fatal arrhythmia. Vision models are increasingly asked to read ECG images, yet no benchmark checks whether they actually measure. The dangerous failure is a model that reports "normal" intervals from habit instead of reading the trace.

## Gap

Existing ECG benchmarks, such as ECGBench and ECG-Reasoning-Benchmark, use real recordings labelled with diagnoses. Real ECGs have no exact interval ground truth, so these benchmarks cannot score a measurement, cannot control difficulty, and do not test whether a model knows when a value cannot be measured.

## Solution

ECG-Measure Bench is an automated pipeline that generates synthetic ECG images with exactly known intervals, asks measurement questions about them, and verifies every reference answer independently of any model. No language model writes or checks an answer key.

1. **Generate.** A 3D cardiac dipole is projected onto the 12 leads from electrode potentials, so Einthoven's law (II = I + III) holds exactly. Nine rhythm families: normal sinus, bradycardia, tachycardia, sinus arrhythmia, atrial fibrillation, PVCs, first-degree AV block, Mobitz I and bundle branch block. QTc is drawn in normal, borderline and prolonged bands.
2. **Print.** Each ECG is rendered at 25 or 50 mm/s, 5, 10 or 20 mm/mV, 150 to 300 dpi, in four grid colours and two layouts, optionally with a machine measurement line that is correct or deliberately wrong (a trap).
3. **Degrade.** Signal noise (baseline wander, mains hum, muscle noise, electrode motion) and phone-photo damage (rotation, perspective, curl, shadow, blur, JPEG), each at severity 1 to 3.
4. **Re-measure.** A classical computer-vision pipeline reads every image from its pixels: grid scale, calibration pulse, layout, trace and wave boundaries (10% of each wave's peak, same rule as the generator).
5. **Adjudicate.** A question exists only when generator truth and pixel measurement agree within tolerance (HR 2 bpm, PR and QRS 10 ms, QT and QTc 20 ms). Disagreements are recorded with a cause, never silently dropped.
6. **Ask.** Seven tiers: scale reading, rate, intervals, QTc, counting, yes/no clinical cut-offs and traps. Abstention items (PR without P waves, blank grids, unreadable photos) test whether a model knows when to stop.

## Dataset

Frozen dataset v1: 1,500 ECGs, 6,090 images and 44,745 questions, split by ECG identity into public test (70%), private test (15%) and dev (15%). Clean-image agreement between generator and pixels is 99%, and at least 89% for every rhythm and print variant. The whole dataset rebuilds from code with every checksum matching its manifest. 278 automated tests pass.

## Validity controls

Every question carries a prior-baseline flag: whether answering textbook-normal values (HR 75, PR 160, QT 400, QTc 420 ms) would already score. Results are reported on all items and on items where that guess is wrong. Blind (no-image) and shuffled-image control sets are prepared. Confidence intervals resample whole ECGs; model comparisons are paired McNemar tests with Holm correction.

## Results

Claude Haiku 5.5, Sonnet 5.5 and Opus 5.5 answered the same 1,301 stratified questions from the public test split. Accuracy means within tolerance: rate 5 bpm or 5%, PR and QRS 20 ms, QT and QTc 40 ms; counts and scale exact.

| Measure | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
| --- | --- | --- | --- |
| Heart rate | 97% | 99% | 100% |
| PR interval | 78% | 90% | 88% |
| QRS duration | 82% | 80% | 69% |
| QT interval | 80% | 91% | 90% |
| QTc | 69% | 80% | 86% |
| All questions | 84% | 87% | 88% |

Opus and Sonnet each beat Haiku (Holm-corrected p = 0.002 and 0.02); Opus and Sonnet are not distinguishable (p = 0.29).

Clinically dangerous answers:

- Prolonged QTc (480 ms or more) reported below 450 ms: 22% Haiku, 14% Sonnet, 11% Opus.
- PR interval reported in atrial fibrillation, where no P waves exist: 5, 9 and 1 of 10. Of the 15 such answers, 13 were exactly the textbook 160 ms.
- Wrong printed machine value copied instead of measured, on 94 trap items: 28%, 40% and 18%.
- Textbook-normal value given on an abnormal ECG: 25%, 25% and 19%.
- Accuracy on heavily degraded phone photos: 57%, 53% and 65%, against 85%, 92% and 85% on clean printouts.

## Why it matters

Heart rate is nearly solved, but QTc, the measurement that decides drug safety, is not. Models fall back on textbook values, copy printed numbers and report intervals that cannot exist. These failures are invisible to diagnosis benchmarks and are exactly the ones that harm patients.

## Prototype and demo

- An Explorer web app shows the leaderboard and, for every ECG and question, each model's answer and reasoning beside the verified answer.
- A results dashboard and a 2:45 introduction video with a live platform demo are included.
- Total API spend for the leaderboard was about $63 of a $100 budget.

## Limits and next steps

ECGs are synthetic, so transfer to real recordings is future work. Some failure rates rest on few items. Photos are verified with their stored geometry. Next: run the blind and shuffled-image controls, a separate prompt experiment, a human audit by two blind reviewers on about 150 images, other model families, and publication of dataset v1.
