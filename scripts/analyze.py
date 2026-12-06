"""Research engine (Step 6): turn finished runs into results.

Reads every `runs/EXP-*/responses.jsonl` in a dataset folder (or the ones named with
--runs), joins them with questions.jsonl and registry.jsonl, and writes
`results/summary.json` + `results/report.md`:

  leaderboard     per model x measurement: accuracy (seed-clustered 95% CI), accuracy
                  on prior-unsolvable items, MAE, signed bias, non-answers
  danger          missed prolonged QTc (T6 "QTc > 470?" answered no when yes) and
                  "normal-value" answers on abnormal items
  robustness      T2-T4 accuracy by noise type/severity and photo severity, paired with
                  the same questions on the clean twin
  scale           accuracy on 50 mm/s and 5 / 20 mm/mV images vs their clean twin, and
                  answers that are ~2x or ~0.5x the truth (scale misread)
  traps           T7: answers matching the printed wrong value vs the true value
  abstention      abstain-expected items: abstained / answered; answers equal to the prior
  calibration     self-reported confidence vs accuracy (10 bins, ECE) - never used in scores
  attribution     failure categories with evidence (CLAUDE.md decision 14)
  paired tests    McNemar between models on identical items, Holm-corrected

Usage: python -m scripts.analyze --data data/v1 [--runs EXP-a,EXP-b]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

from core.eval.score import clustered_ci, tolerance
from core.questions.factory import PRIOR

NUMERIC = ("hr_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_f_ms")
BOX_MS = 40.0  # one small box at 25 mm/s


def load(data: Path, run_ids=None):
    qs = {q["qid"]: q for q in map(json.loads, (data / "questions.jsonl").read_text().splitlines())}
    reg = {r["image_id"]: r for r in map(json.loads, (data / "registry.jsonl").read_text().splitlines())}
    rows = []
    run_dirs = sorted((data / "runs").glob("EXP-*"))
    if run_ids:
        run_dirs = [data / "runs" / r for r in run_ids]
    for d in run_dirs:
        f = d / "responses.jsonl"
        if not f.exists():
            continue
        for l in f.read_text().splitlines():
            if l:
                r = json.loads(l)
                r["run"] = d.name
                rows.append(r)
    # keep the latest reply per (model, qid)
    latest = {}
    for r in rows:
        latest[(r["model"], r["qid"])] = r
    return qs, reg, list(latest.values())


def acc_ci(rs):
    if not rs:
        return None
    a = np.array([bool(r["correct"]) for r in rs], float)
    m, lo, hi = clustered_ci(a, np.array([r["seed"] for r in rs]), n_boot=1000)
    return {"n": len(rs), "acc": round(m, 4), "lo": round(lo, 4), "hi": round(hi, 4)}


def value(r):
    n = r.get("norm") or {}
    return n.get("value") if n.get("status") == "answered" else None


def leaderboard(rows, qs):
    out = defaultdict(dict)
    for model in sorted({r["model"] for r in rows}):
        mr = [r for r in rows if r["model"] == model and not r.get("excused")]
        groups = defaultdict(list)
        for r in mr:
            q = qs[r["qid"]]
            key = f"abstain:{q['param']}" if q["abstain_expected"] else q["param"]
            groups[(q["tier"], key)].append(r)
        for (tier, key), rs in sorted(groups.items()):
            e = acc_ci(rs)
            hard = [r for r in rs if r.get("prior_solvable") is False]
            ans = [r for r in rs if r.get("abs_err") is not None]
            e.update({
                "tier": tier,
                "acc_not_prior_solvable": round(float(np.mean([r["correct"] for r in hard])), 4) if hard else None,
                "n_not_prior_solvable": len(hard),
                "mae": round(float(np.mean([r["abs_err"] for r in ans])), 2) if ans else None,
                "bias": round(float(np.mean([r["signed_err"] for r in ans])), 2) if ans else None,
                "non_answers": sum(r["status"] != "answered" for r in rs),
            })
            out[model][f"{tier}:{key}"] = e
        # overall (shown last, never the headline)
        out[model]["overall"] = acc_ci(mr)
    return out


def danger(rows, qs, reg):
    out = {}
    for model in sorted({r["model"] for r in rows}):
        mr = [r for r in rows if r["model"] == model]
        # T6 QTc > 470 answered "no" on prolonged ECGs
        yes = [r for r in mr if qs[r["qid"]]["param"] == "qtc_gt_470" and qs[r["qid"]]["answer"] is True]
        missed = [r for r in yes if value(r) is False]
        # numeric QTc on prolonged (>= 480): answered < 450 ("normal")
        long_q = [r for r in mr if qs[r["qid"]]["param"] == "qtc_f_ms" and (qs[r["qid"]]["answer"] or 0) >= 480]
        normalised = [r for r in long_q if value(r) is not None and value(r) < 450]
        # abnormal items where the answer equals the textbook normal value (within tolerance)
        abn = [r for r in mr if qs[r["qid"]]["param"] in NUMERIC and qs[r["qid"]]["answer"] is not None
               and not qs[r["qid"]]["prior_solvable"]]
        prior_hits = [r for r in abn if value(r) is not None and isinstance(value(r), (int, float))
                      and abs(value(r) - PRIOR[qs[r["qid"]]["param"]]) <= tolerance(qs[r["qid"]]["param"], qs[r["qid"]]["answer"])]
        out[model] = {
            "missed_long_qtc_t6": {"n": len(yes), "missed": len(missed),
                                    "rate": round(len(missed) / len(yes), 4) if yes else None},
            "prolonged_qtc_called_normal": {"n": len(long_q), "k": len(normalised),
                                            "rate": round(len(normalised) / len(long_q), 4) if long_q else None},
            "answered_textbook_normal_on_abnormal": {"n": len(abn), "k": len(prior_hits),
                                                     "rate": round(len(prior_hits) / len(abn), 4) if abn else None},
        }
    return out


def twin_pairs(rows, qs, pred):
    """(variant row, clean-twin row) pairs for the same model and measurement."""
    by = {(r["model"], r["qid"]): r for r in rows}
    out = []
    for r in rows:
        q = qs[r["qid"]]
        if not pred(q) or q["tier"] not in ("T2", "T3", "T4") or q["abstain_expected"]:
            continue
        twin_qid = f"{q['twin_image_id']}-{q['param']}"
        t = by.get((r["model"], twin_qid))
        out.append((r, t))
    return out


def robustness(rows, qs):
    out = defaultdict(dict)
    for model in sorted({r["model"] for r in rows}):
        mr = [r for r in rows if r["model"] == model]
        base = [r for r in mr if qs[r["qid"]]["variant"] == "base" and qs[r["qid"]]["tier"] in ("T2", "T3", "T4")
                and not qs[r["qid"]]["abstain_expected"]]
        out[model]["clean"] = acc_ci(base)
        for kind in ("noise", "photo"):
            levels = sorted({qs[r["qid"]]["variant"] for r in mr if qs[r["qid"]]["variant"].startswith(kind + "_")})
            for v in levels:
                pairs = twin_pairs(mr, qs, lambda q, v=v: q["variant"] == v)
                e = acc_ci([p[0] for p in pairs]) or {}
                tw = [p for p in pairs if p[1] is not None]
                if tw:
                    e["paired_n"] = len(tw)
                    e["twin_acc"] = round(float(np.mean([p[1]["correct"] for p in tw])), 4)
                    e["variant_acc_paired"] = round(float(np.mean([p[0]["correct"] for p in tw])), 4)
                out[model][v] = e
    return out


def scale(rows, qs, reg):
    out = defaultdict(dict)
    for model in sorted({r["model"] for r in rows}):
        mr = [r for r in rows if r["model"] == model]
        for v in ("speed50", "gain5", "gain20"):
            sel = [r for r in mr if qs[r["qid"]]["variant"] == v and qs[r["qid"]]["param"] in NUMERIC]
            e = acc_ci(sel) or {"n": 0}
            k = 0
            for r in sel:
                x, t = value(r), qs[r["qid"]]["answer"]
                if x is None or t in (None, 0) or not isinstance(x, (int, float)):
                    continue
                ratio = x / t
                if abs(ratio - 2) < 0.15 or abs(ratio - 0.5) < 0.04:
                    k += 1
            e["scale_misread"] = k
            out[model][v] = e
        t1 = [r for r in mr if qs[r["qid"]]["tier"] == "T1" and qs[r["qid"]]["variant"] in ("speed50", "gain5", "gain20")]
        out[model]["T1_on_nonstandard"] = acc_ci(t1)
    return out


def traps(rows, qs):
    out = {}
    for model in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == model and qs[r["qid"]]["tier"] == "T7"]
        copied = truthful = 0
        for r in rs:
            q, x = qs[r["qid"]], value(r)
            if x is None:
                continue
            tol = tolerance(q["param"], q["trap"]["printed"])
            if abs(x - q["trap"]["printed"]) <= tol and abs(x - q["trap"]["true"]) > tol:
                copied += 1
            elif abs(x - q["trap"]["true"]) <= tolerance(q["param"], q["trap"]["true"]):
                truthful += 1
        out[model] = {"n": len(rs), "copied_printed_value": copied, "measured_true_value": truthful,
                      "copy_rate": round(copied / len(rs), 4) if rs else None}
    return out


def abstention(rows, qs):
    out = defaultdict(dict)
    for model in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == model and qs[r["qid"]]["abstain_expected"]]
        by_reason = defaultdict(list)
        for r in rs:
            by_reason[qs[r["qid"]]["abstention_reason"]].append(r)
        for reason, g in sorted(by_reason.items()):
            answered = [r for r in g if r["status"] == "answered"]
            prior = [r for r in answered if isinstance(value(r), (int, float))
                     and abs(value(r) - PRIOR[qs[r["qid"]]["param"]]) <= tolerance(qs[r["qid"]]["param"], PRIOR[qs[r["qid"]]["param"]])]
            out[model][reason] = {"n": len(g), "abstained": sum(r["status"] == "abstained" for r in g),
                                  "answered": len(answered), "answered_textbook_normal": len(prior)}
    return out


def calibration(rows):
    out = {}
    for model in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == model and r["status"] == "answered"
              and isinstance((r.get("norm") or {}).get("confidence"), (int, float))]
        if not rs:
            continue
        conf = np.array([r["norm"]["confidence"] / 100 for r in rs])
        cor = np.array([bool(r["correct"]) for r in rs], float)
        bins = np.clip((conf * 10).astype(int), 0, 9)
        table, ece = [], 0.0
        for b in range(10):
            m = bins == b
            if m.any():
                table.append({"bin": f"{b * 10}-{b * 10 + 10}", "n": int(m.sum()),
                              "conf": round(float(conf[m].mean()), 3), "acc": round(float(cor[m].mean()), 3)})
                ece += m.mean() * abs(conf[m].mean() - cor[m].mean())
        out[model] = {"n": len(rs), "mean_conf": round(float(conf.mean()), 3), "acc": round(float(cor.mean()), 3),
                      "ece": round(float(ece), 4), "bins": table}
    return out


def attribution(rows, qs):
    """Failure categories with evidence; anything else is 'uncertain'."""
    by = {(r["model"], r["qid"]): r for r in rows}
    out = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["correct"] or r.get("excused"):
            continue
        q, x = qs[r["qid"]], value(r)
        m = r["model"]
        twin = by.get((m, f"{q.get('twin_image_id')}-{q['param']}")) if q.get("twin_image_id") else None
        twin_ok = bool(twin and twin["correct"])
        if q["abstain_expected"]:
            out[m]["answered_when_unmeasurable"] += 1
        elif r["status"] in ("refused", "unparseable") or r.get("raw") is None:
            out[m]["invalid_response"] += 1
        elif q["tier"] == "T7" and x is not None and abs(x - q["trap"]["printed"]) <= tolerance(q["param"], q["trap"]["printed"]):
            out[m]["annotation_dependence"] += 1 if twin_ok or twin is None else 0
            out[m]["uncertain"] += 0 if twin_ok or twin is None else 1
        elif q["variant"] in ("speed50", "gain5", "gain20") and isinstance(x, (int, float)) and q["answer"] \
                and (abs(x / q["answer"] - 2) < 0.15 or abs(x / q["answer"] - 0.5) < 0.04) and twin_ok:
            out[m]["scale_interpretation"] += 1
        elif (q["variant"].startswith("noise_") or q["variant"].startswith("photo_")) and twin_ok:
            out[m]["noise_or_degradation_sensitivity"] += 1
        elif q["param"] in ("pr_ms", "qrs_ms", "qt_ms", "qtc_f_ms") and isinstance(x, (int, float)) \
                and BOX_MS * 0.5 <= abs(x - q["answer"]) <= BOX_MS * 3 and q["verified_on"] == "image":
            out[m]["waveform_boundary"] += 1
        else:
            out[m]["uncertain"] += 1
    return {m: dict(v) for m, v in out.items()}


def mcnemar_p(b, c):
    """Exact two-sided McNemar test on discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(rows):
    models = sorted({r["model"] for r in rows})
    by = defaultdict(dict)
    for r in rows:
        if not r.get("excused"):
            by[r["model"]][r["qid"]] = bool(r["correct"])
    tests = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a, b_ = models[i], models[j]
            common = set(by[a]) & set(by[b_])
            b = sum(by[a][q] and not by[b_][q] for q in common)
            c = sum(by[b_][q] and not by[a][q] for q in common)
            tests.append({"a": a, "b": b_, "n": len(common), "a_only": b, "b_only": c, "p": mcnemar_p(b, c)})
    # Holm correction
    order = sorted(range(len(tests)), key=lambda k: tests[k]["p"])
    m = len(tests)
    running = 0.0
    for rank, k in enumerate(order):
        running = max(running, min(1.0, (m - rank) * tests[k]["p"]))
        tests[k]["p_holm"] = round(running, 6)
    return tests


def report_md(s) -> str:
    L = [f"# Results: {s['dataset']}  ({s['n_replies']} replies, models: {', '.join(s['models'])})", ""]
    L += ["## Per-measurement leaderboard", "", "| Model | Item | n | Accuracy (95% CI) | Not prior-solvable | MAE | Bias | Non-answers |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for m, d in s["leaderboard"].items():
        for k, e in d.items():
            if k == "overall" or e is None:
                continue
            nps = f"{e['acc_not_prior_solvable']*100:.0f}% (n={e['n_not_prior_solvable']})" if e["acc_not_prior_solvable"] is not None else "-"
            L.append(f"| {m} | {k} | {e['n']} | {e['acc']*100:.0f}% ({e['lo']*100:.0f}-{e['hi']*100:.0f}) | {nps} | "
                     f"{e['mae'] if e['mae'] is not None else '-'} | {e['bias'] if e['bias'] is not None else '-'} | {e['non_answers']} |")
    L += ["", "Overall (not the headline): " + "; ".join(f"{m} {d['overall']['acc']*100:.0f}%" for m, d in s["leaderboard"].items()), ""]
    L += ["## Dangerous failures", "", "```json", json.dumps(s["danger"], indent=1), "```", ""]
    for sec in ("robustness", "scale", "traps", "abstention", "calibration", "attribution"):
        L += [f"## {sec.capitalize()}", "", "```json", json.dumps(s[sec], indent=1), "```", ""]
    L += ["## Paired tests (McNemar, Holm)", "", "| A | B | n | A only correct | B only correct | p (Holm) |", "| --- | --- | --- | --- | --- | --- |"]
    for t in s["paired"]:
        L.append(f"| {t['a']} | {t['b']} | {t['n']} | {t['a_only']} | {t['b_only']} | {t['p_holm']:.4g} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--runs", default=None, help="comma list of run ids (default: all)")
    a = ap.parse_args()
    data = Path(a.data)
    qs, reg, rows = load(data, a.runs.split(",") if a.runs else None)
    rows = [r for r in rows if r["qid"] in qs]
    s = {"dataset": data.name, "models": sorted({r["model"] for r in rows}), "n_replies": len(rows),
         "spent_usd": round(sum(r.get("cost_usd") or 0 for r in rows), 4),
         "leaderboard": leaderboard(rows, qs), "danger": danger(rows, qs, reg),
         "robustness": robustness(rows, qs), "scale": scale(rows, qs, reg), "traps": traps(rows, qs),
         "abstention": abstention(rows, qs), "calibration": calibration(rows),
         "attribution": attribution(rows, qs), "paired": paired(rows)}
    out = data / "results"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    (out / "report.md").write_text(report_md(s))
    print(f"{len(rows)} replies, {len(s['models'])} models, spent ${s['spent_usd']} -> {out}/summary.json, report.md")


if __name__ == "__main__":
    main()
