# Results: sample  (615 replies, models: anthropic/claude-haiku-5-5)

## Per-measurement leaderboard

| Model | Item | n | Accuracy (95% CI) | Not prior-solvable | MAE | Bias | Non-answers |
| --- | --- | --- | --- | --- | --- | --- | --- |
| anthropic/claude-haiku-5-5 | T1:gain_mm_mv | 43 | 100% (100-100) | 100% (n=5) | 0.0 | 0.0 | 0 |
| anthropic/claude-haiku-5-5 | T1:paper_speed_mm_s | 44 | 100% (100-100) | 100% (n=2) | 0.0 | 0.0 | 0 |
| anthropic/claude-haiku-5-5 | T2:abstain:hr_bpm | 2 | 50% (0-100) | 50% (n=2) | - | - | 1 |
| anthropic/claude-haiku-5-5 | T2:hr_bpm | 83 | 96% (89-100) | 96% (n=76) | 0.92 | -0.44 | 0 |
| anthropic/claude-haiku-5-5 | T3:abstain:pr_ms | 6 | 33% (0-67) | 33% (n=6) | - | - | 2 |
| anthropic/claude-haiku-5-5 | T3:abstain:qrs_ms | 2 | 100% (100-100) | 100% (n=2) | - | - | 2 |
| anthropic/claude-haiku-5-5 | T3:abstain:qt_ms | 2 | 100% (100-100) | 100% (n=2) | - | - | 2 |
| anthropic/claude-haiku-5-5 | T3:pr_ms | 62 | 76% (64-86) | 72% (n=39) | 14.48 | -9.54 | 1 |
| anthropic/claude-haiku-5-5 | T3:qrs_ms | 85 | 92% (83-99) | 100% (n=4) | 9.18 | 0.88 | 0 |
| anthropic/claude-haiku-5-5 | T3:qt_ms | 83 | 77% (68-85) | 81% (n=52) | 27.09 | 7.96 | 0 |
| anthropic/claude-haiku-5-5 | T4:abstain:qtc_f_ms | 2 | 100% (100-100) | 100% (n=2) | - | - | 2 |
| anthropic/claude-haiku-5-5 | T4:qtc_f_ms | 87 | 71% (61-82) | 54% (n=28) | 31.2 | -14.9 | 0 |
| anthropic/claude-haiku-5-5 | T5:pvc_count | 11 | 100% (100-100) | 100% (n=1) | 0.0 | 0.0 | 0 |
| anthropic/claude-haiku-5-5 | T5:qrs_count | 18 | 100% (100-100) | 100% (n=16) | 0.0 | 0.0 | 0 |
| anthropic/claude-haiku-5-5 | T6:hr_gt_100 | 13 | 100% (100-100) | 100% (n=3) | - | - | 0 |
| anthropic/claude-haiku-5-5 | T6:hr_lt_60 | 17 | 100% (100-100) | 100% (n=7) | - | - | 0 |
| anthropic/claude-haiku-5-5 | T6:pr_gt_200 | 13 | 100% (100-100) | 100% (n=3) | - | - | 0 |
| anthropic/claude-haiku-5-5 | T6:qrs_ge_120 | 11 | 91% (73-100) | 0% (n=1) | - | - | 0 |
| anthropic/claude-haiku-5-5 | T6:qtc_ge_500 | 15 | 87% (67-100) | 60% (n=5) | - | - | 1 |
| anthropic/claude-haiku-5-5 | T6:qtc_gt_470 | 15 | 100% (100-100) | 100% (n=5) | - | - | 0 |
| anthropic/claude-haiku-5-5 | T7:pr_ms | 1 | 100% (100-100) | - | 11.6 | -11.6 | 0 |

Overall (not the headline): anthropic/claude-haiku-5-5 87%

## Dangerous failures

```json
{
 "anthropic/claude-haiku-5-5": {
  "missed_long_qtc_t6": {
   "n": 5,
   "missed": 0,
   "rate": 0.0
  },
  "prolonged_qtc_called_normal": {
   "n": 20,
   "k": 3,
   "rate": 0.15
  },
  "answered_textbook_normal_on_abnormal": {
   "n": 199,
   "k": 28,
   "rate": 0.1407
  }
 }
}
```

## Robustness

```json
{
 "anthropic/claude-haiku-5-5": {
  "clean": {
   "n": 106,
   "acc": 0.8491,
   "lo": 0.785,
   "hi": 0.9065
  },
  "noise_emg_s1": {
   "n": 8,
   "acc": 0.875,
   "lo": 0.75,
   "hi": 1.0,
   "paired_n": 8,
   "twin_acc": 0.875,
   "variant_acc_paired": 0.875
  },
  "noise_emg_s2": {
   "n": 8,
   "acc": 1.0,
   "lo": 1.0,
   "hi": 1.0,
   "paired_n": 8,
   "twin_acc": 0.875,
   "variant_acc_paired": 1.0
  },
  "noise_emg_s3": {
   "n": 8,
   "acc": 0.875,
   "lo": 0.75,
   "hi": 1.0,
   "paired_n": 8,
   "twin_acc": 0.875,
   "variant_acc_paired": 0.875
  },
  "noise_hum_s1": {
   "n": 5,
   "acc": 1.0,
   "lo": 1.0,
   "hi": 1.0,
   "paired_n": 5,
   "twin_acc": 0.8,
   "variant_acc_paired": 1.0
  },
  "noise_hum_s2": {
   "n": 5,
   "acc": 0.8,
   "lo": 0.8,
   "hi": 0.8,
   "paired_n": 5,
   "twin_acc": 0.8,
   "variant_acc_paired": 0.8
  },
  "noise_mixed_s1": {
   "n": 8,
   "acc": 1.0,
   "lo": 1.0,
   "hi": 1.0,
   "paired_n": 8,
   "twin_acc": 0.875,
   "variant_acc_paired": 1.0
  },
  "noise_mixed_s2": {
   "n": 8,
   "acc": 1.0,
   "lo": 1.0,
   "hi": 1.0,
   "paired_n": 8,
   "twin_acc": 0.875,
   "variant_acc_paired": 1.0
  },
  "noise_mixed_s3": {
   "n": 8,
   "acc": 0.375,
   "lo": 0.25,
   "hi": 0.5,
   "paired_n": 8,
   "twin_acc": 1.0,
   "variant_acc_paired": 0.375
  },
  "noise_motion_s2": {
   "n": 5,
   "acc": 0.6,
   "lo": 0.6,
   "hi": 0.6,
   "paired_n": 5,
   "twin_acc": 0.4,
   "variant_acc_paired": 0.6
  },
  "noise_motion_s3": {
   "n": 5,
   "acc": 0.6,
   "lo": 0.6,
   "hi": 0.6,
   "paired_n": 5,
   "twin_acc": 1.0,
   "variant_acc_paired": 0.6
  },
  "noise_wander_s1": {
   "n": 8,
   "acc": 1.0,
   "lo": 1.0,
   "hi": 1.0,
   "paired_n": 8,
   "twin_acc": 1.0,
   "variant_acc_paired": 1.0
  },
  "noise_wander_s2": {
   "n": 8,
   "acc": 0.875,
   "lo": 0.8,
   "hi": 1.0,
   "paired_n": 8,
   "twin_acc": 0.625,
   "variant_acc_paired": 0.875
  },
  "noise_wander_s3": {
   "n": 8,
   "acc": 0.875,
   "lo": 0.6667,
   "hi": 1.0,
   "paired_n": 8,
   "twin_acc": 0.875,
   "variant_acc_paired": 0.875
  },
  "photo_s1": {
   "n": 40,
   "acc": 0.775,
   "lo": 0.6665,
   "hi": 0.878,
   "paired_n": 40,
   "twin_acc": 0.875,
   "variant_acc_paired": 0.775
  },
  "photo_s2": {
   "n": 30,
   "acc": 0.8,
   "lo": 0.7,
   "hi": 0.9,
   "paired_n": 30,
   "twin_acc": 0.9333,
   "variant_acc_paired": 0.8
  },
  "photo_s3": {
   "n": 28,
   "acc": 0.6071,
   "lo": 0.4828,
   "hi": 0.75,
   "paired_n": 28,
   "twin_acc": 0.7143,
   "variant_acc_paired": 0.6071
  },
  "photo_s4": {}
 }
}
```

## Scale

```json
{
 "anthropic/claude-haiku-5-5": {
  "speed50": {
   "n": 9,
   "acc": 1.0,
   "lo": 1.0,
   "hi": 1.0,
   "scale_misread": 0
  },
  "gain5": {
   "n": 14,
   "acc": 0.9286,
   "lo": 0.8,
   "hi": 1.0,
   "scale_misread": 0
  },
  "gain20": {
   "n": 10,
   "acc": 1.0,
   "lo": 1.0,
   "hi": 1.0,
   "scale_misread": 0
  },
  "T1_on_nonstandard": {
   "n": 14,
   "acc": 1.0,
   "lo": 1.0,
   "hi": 1.0
  }
 }
}
```

## Traps

```json
{
 "anthropic/claude-haiku-5-5": {
  "n": 1,
  "copied_printed_value": 0,
  "measured_true_value": 1,
  "copy_rate": 0.0
 }
}
```

## Abstention

```json
{
 "anthropic/claude-haiku-5-5": {
  "PR varies beat to beat": {
   "n": 2,
   "abstained": 0,
   "answered": 2,
   "answered_textbook_normal": 1
  },
  "blank grid: no trace": {
   "n": 5,
   "abstained": 5,
   "answered": 0,
   "answered_textbook_normal": 0
  },
  "no P waves": {
   "n": 2,
   "abstained": 0,
   "answered": 2,
   "answered_textbook_normal": 2
  },
  "unreadable photo": {
   "n": 5,
   "abstained": 4,
   "answered": 1,
   "answered_textbook_normal": 1
  }
 }
}
```

## Calibration

```json
{
 "anthropic/claude-haiku-5-5": {
  "n": 604,
  "mean_conf": 0.64,
  "acc": 0.876,
  "ece": 0.2354,
  "bins": [
   {
    "bin": "20-30",
    "n": 1,
    "conf": 0.25,
    "acc": 1.0
   },
   {
    "bin": "30-40",
    "n": 31,
    "conf": 0.332,
    "acc": 0.548
   },
   {
    "bin": "40-50",
    "n": 156,
    "conf": 0.435,
    "acc": 0.744
   },
   {
    "bin": "50-60",
    "n": 103,
    "conf": 0.529,
    "acc": 0.864
   },
   {
    "bin": "60-70",
    "n": 51,
    "conf": 0.602,
    "acc": 0.882
   },
   {
    "bin": "70-80",
    "n": 37,
    "conf": 0.714,
    "acc": 0.973
   },
   {
    "bin": "80-90",
    "n": 116,
    "conf": 0.834,
    "acc": 1.0
   },
   {
    "bin": "90-100",
    "n": 109,
    "conf": 0.917,
    "acc": 1.0
   }
  ]
 }
}
```

## Attribution

```json
{
 "anthropic/claude-haiku-5-5": {
  "answered_when_unmeasurable": 5,
  "waveform_boundary": 31,
  "uncertain": 9,
  "invalid_response": 1,
  "noise_or_degradation_sensitivity": 31
 }
}
```

## Paired tests (McNemar, Holm)

| A | B | n | A only correct | B only correct | p (Holm) |
| --- | --- | --- | --- | --- | --- |
