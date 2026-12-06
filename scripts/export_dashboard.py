"""Flatten results/summary.json into one tidy CSV for the results dashboard.

One row per (section, model, item): value is an accuracy or rate in 0-1 unless the
`unit` column says otherwise; lo/hi are the seed-clustered 95% CI where there is one.

Usage: python -m scripts.export_dashboard --data data/v1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ITEM_LABEL = {
    "T2:hr_bpm": "Heart rate", "T3:pr_ms": "PR interval", "T3:qrs_ms": "QRS duration",
    "T3:qt_ms": "QT interval", "T4:qtc_f_ms": "QTc (Fridericia)",
    "T1:paper_speed_mm_s": "Paper speed", "T1:gain_mm_mv": "Gain",
    "T5:qrs_count": "QRS count", "T5:pvc_count": "PVC count",
}


def short(model: str) -> str:
    return model.split("/")[-1].replace("claude-", "").replace("-", " ").title().replace(" 5 5", " 5.5")


def rows_from(s: dict) -> list[dict]:
    out = []

    def add(section, model, item, value, n=None, lo=None, hi=None, unit="share", order=0):
        out.append({"section": section, "model": short(model), "item": item, "value": value, "n": n,
                    "lo": lo, "hi": hi, "unit": unit, "order": order})

    for m, lb in s["leaderboard"].items():
        t6 = [e for k, e in lb.items() if k.startswith("T6:") and e]
        for i, (k, label) in enumerate(ITEM_LABEL.items()):
            e = lb.get(k)
            if e:
                add("leaderboard", m, label, e["acc"], e["n"], e["lo"], e["hi"], order=i)
                if e.get("acc_not_prior_solvable") is not None:
                    add("leaderboard_hard", m, label, e["acc_not_prior_solvable"], e["n_not_prior_solvable"], order=i)
        if t6:
            n = sum(e["n"] for e in t6)
            add("leaderboard", m, "Clinical yes/no", sum(e["acc"] * e["n"] for e in t6) / n, n, order=20)
        t7 = [e for k, e in lb.items() if k.startswith("T7:") and e]
        if t7:
            n = sum(e["n"] for e in t7)
            add("leaderboard", m, "Trap items", sum(e["acc"] * e["n"] for e in t7) / n, n, order=21)
        ab = [e for k, e in lb.items() if ":abstain:" in k and e]
        if ab:
            n = sum(e["n"] for e in ab)
            add("leaderboard", m, "Says when it can't measure", sum(e["acc"] * e["n"] for e in ab) / n, n, order=22)
        o = lb["overall"]
        add("overall", m, "All questions", o["acc"], o["n"], o["lo"], o["hi"])

    for m, d in s["danger"].items():
        add("danger", m, "Prolonged QTc reported as normal", d["prolonged_qtc_called_normal"]["rate"],
            d["prolonged_qtc_called_normal"]["n"], order=0)
        add("danger", m, "Missed QTc > 470 ms (yes/no)", d["missed_long_qtc_t6"]["rate"], d["missed_long_qtc_t6"]["n"], order=1)
        add("danger", m, "Textbook-normal answer on an abnormal ECG", d["answered_textbook_normal_on_abnormal"]["rate"],
            d["answered_textbook_normal_on_abnormal"]["n"], order=2)
    for m, t in s["traps"].items():
        add("danger", m, "Copied a wrong printed value", t["copy_rate"], t["n"], order=3)
    for m, ab in s["abstention"].items():
        for reason, e in ab.items():
            if e["n"]:
                add("abstention", m, reason, e["abstained"] / e["n"], e["n"], order=0)
                if e["answered"]:
                    add("abstention_normal", m, reason, e["answered_textbook_normal"] / e["answered"], e["answered"], order=0)

    for m, r in s["robustness"].items():
        def lvl(v):
            return int(v.rsplit("_s", 1)[1]) if "_s" in v else 0
        add("robustness", m, "clean", r["clean"]["acc"], r["clean"]["n"], r["clean"]["lo"], r["clean"]["hi"], order=0)
        for kind in ("photo", "noise"):
            for sev in (1, 2, 3):
                es = [e for v, e in r.items() if v.startswith(kind + "_") and lvl(v) == sev and e and e.get("n")]
                if es:
                    n = sum(e["n"] for e in es)
                    add("robustness", m, f"{kind} {sev}", sum(e["acc"] * e["n"] for e in es) / n, n, order=sev)
    for m, c in s["calibration"].items():
        add("calibration", m, "Expected calibration error", c["ece"], c["n"], unit="ece")
        add("calibration", m, "Mean confidence", c["mean_conf"], c["n"])
        add("calibration", m, "Accuracy when answering", c["acc"], c["n"])
    for t in s["paired"]:
        out.append({"section": "paired", "model": f"{short(t['a'])} vs {short(t['b'])}", "item": "McNemar p (Holm)",
                    "value": t["p_holm"], "n": t["n"], "lo": t["a_only"], "hi": t["b_only"], "unit": "p", "order": 0})
    for r in out:
        for k in ("value", "lo", "hi"):
            if isinstance(r[k], float):
                r[k] = round(r[k], 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    a = ap.parse_args()
    d = Path(a.data) / "results"
    s = json.loads((d / "summary.json").read_text())
    rows = rows_from(s)
    with open(d / "dashboard.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["section", "model", "item", "value", "n", "lo", "hi", "unit", "order"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows -> {d / 'dashboard.csv'}")


if __name__ == "__main__":
    main()
