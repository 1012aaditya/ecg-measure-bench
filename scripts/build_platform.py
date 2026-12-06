"""Build the ECG-Measure Bench Explorer (a static web app) from v1 and the leaderboard runs.

Writes platform/data.json and platform/assets/*.jpg (both gitignored; platform/index.html
is the tracked app). Picks ECGs from the public_test split that every model answered,
covering every rhythm, plus the featured examples used in the demo.

Usage: python -m scripts.build_platform --data data/v1
       python -m http.server 8765 --directory platform     # then open http://localhost:8765
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image

FEATURED = ["ecg_000094", "ecg_000010", "ecg_000117", "ecg_000050"]
PER_RHYTHM = 4
RHYTHM_LABEL = {"normal_sinus": "Normal sinus", "sinus_brady": "Sinus bradycardia", "sinus_tachy": "Sinus tachycardia",
                "sinus_arrhythmia": "Sinus arrhythmia", "af": "Atrial fibrillation", "pvc": "PVCs",
                "avb1": "1st-degree AV block", "mobitz1": "Mobitz I", "bbb": "Bundle branch block"}


def excerpt(raw: str | None, n=420) -> str:
    if not raw:
        return ""
    body = re.sub(r"\{[^{}]*\}\s*$", "", raw.strip()).strip()
    body = re.sub(r"\s+", " ", body)
    return ("…" + body[-n:]) if len(body) > n else body


def short(m):
    return m.split("/")[-1].replace("claude-", "").replace("-", " ").title().replace(" 5 5", " 5.5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--out", default="platform")
    a = ap.parse_args()
    d, out = Path(a.data), Path(a.out)
    (out / "assets").mkdir(parents=True, exist_ok=True)
    qs = {q["qid"]: q for q in map(json.loads, (d / "questions.jsonl").read_text().splitlines())}
    reg = {r["image_id"]: r for r in map(json.loads, (d / "registry.jsonl").read_text().splitlines())}
    replies = defaultdict(dict)
    for run in sorted((d / "runs").glob("EXP-2*")):
        for l in (run / "responses.jsonl").read_text().splitlines():
            r = json.loads(l)
            replies[r["qid"]][r["model"]] = r
    models = sorted({m for v in replies.values() for m in v})
    full = {q for q, v in replies.items() if len(v) == len(models)}
    by_ecg = defaultdict(list)
    for qid in full:
        by_ecg[qs[qid]["ecg_id"]].append(qid)

    # choose ECGs: featured first, then the ones with most answered questions per rhythm
    chosen, per = list(FEATURED), defaultdict(int)
    for e in chosen:
        per[reg[f"{e}_base"]["signal"]["rhythm"]] += 1
    for e in sorted(by_ecg, key=lambda e: -len(by_ecg[e])):
        rh = reg[f"{e}_base"]["signal"]["rhythm"]
        if e not in chosen and per[rh] < PER_RHYTHM:
            chosen.append(e)
            per[rh] += 1

    ecgs = []
    for e in chosen:
        base = reg[f"{e}_base"]
        imgs = []
        for r in (r for r in reg.values() if r["ecg_id"] == e):
            src = d / r["image"]
            dst = out / "assets" / f"{r['image_id']}.jpg"
            if not dst.exists():
                im = Image.open(src).convert("RGB")
                im.thumbnail((2000, 2000))
                im.save(dst, quality=86)
            kind = ("Clean printout" if r["variant"] == "base" else
                    f"Phone photo, severity {r['variant'][-1]}" if r["variant"].startswith("photo_s") else
                    f"Signal noise: {r['noise']['type']}, severity {r['noise']['severity']}" if r.get("noise") else
                    "Blank grid" if r["variant"] == "blank" else
                    {"speed50": "50 mm/s", "gain5": "5 mm/mV", "gain20": "20 mm/mV", "dpi150": "150 dpi", "dpi200": "200 dpi",
                     "grid_green": "Green grid", "grid_blue": "Blue grid", "grid_gray": "Gray grid", "layout_6x2": "6x2 layout",
                     "ann_correct": "Machine annotation", "ann_trap": "Trap: wrong printed value"}.get(r["variant"], r["variant"]))
            imgs.append({"image_id": r["image_id"], "variant": r["variant"], "label": kind, "src": f"assets/{dst.name}"})
        order = {"base": 0}
        imgs.sort(key=lambda i: (order.get(i["variant"], 1 if not i["variant"].startswith(("noise", "photo")) else 2 if i["variant"].startswith("noise") else 3)))
        questions = []
        for qid in sorted(by_ecg.get(e, [])):
            q = qs[qid]
            rs = []
            for m in models:
                r = replies[qid][m]
                n = r.get("norm") or {}
                rs.append({"model": short(m), "status": n.get("status"), "value": n.get("value"),
                           "confidence": n.get("confidence"), "correct": bool(r["correct"]), "excused": r.get("excused", False),
                           "reasoning": excerpt(r.get("raw"))})
            questions.append({"qid": qid, "image_id": q["image_id"], "tier": q["tier"], "param": q["param"], "text": q["text"],
                              "unit": q["unit"], "answer": q["answer"], "abstain_expected": q["abstain_expected"],
                              "abstention_reason": q["abstention_reason"], "trap": q.get("trap"),
                              "verified_on": q["verified_on"], "replies": rs})
        t = base["truth"]
        ecgs.append({"ecg_id": e, "rhythm": base["signal"]["rhythm"], "rhythm_label": RHYTHM_LABEL[base["signal"]["rhythm"]],
                     "qtc_band": base["signal"]["qtc_band"], "split": base["split"],
                     "truth": {k: t.get(k) for k in ("hr_bpm", "pr_ms", "qrs_ms", "qt_ms", "qtc_f_ms")},
                     "featured": e in FEATURED, "images": imgs, "questions": questions})

    s = json.loads((d / "results" / "summary.json").read_text())
    man = json.loads((d / "MANIFEST.json").read_text())
    board = []
    labels = {"T2:hr_bpm": "Heart rate", "T3:pr_ms": "PR", "T3:qrs_ms": "QRS", "T3:qt_ms": "QT", "T4:qtc_f_ms": "QTc",
              "T1:paper_speed_mm_s": "Paper speed", "T1:gain_mm_mv": "Gain", "T5:qrs_count": "QRS count", "T5:pvc_count": "PVC count"}
    for k, lab in labels.items():
        row = {"item": lab}
        for m in models:
            e = s["leaderboard"][m].get(k)
            row[short(m)] = None if not e else {"acc": e["acc"], "lo": e["lo"], "hi": e["hi"], "hard": e["acc_not_prior_solvable"], "n": e["n"]}
        board.append(row)
    danger = []
    for m in models:
        dg, ab = s["danger"][m], s["abstention"][m].get("no P waves", {})
        danger.append({"model": short(m),
                       "prolonged_normal": dg["prolonged_qtc_called_normal"]["rate"],
                       "textbook_normal": dg["answered_textbook_normal_on_abnormal"]["rate"],
                       "trap_copy": s["traps"][m]["copy_rate"], "trap_n": s["traps"][m]["n"],
                       "af_pr": (ab.get("answered", 0) / ab["n"]) if ab.get("n") else None, "af_n": ab.get("n"),
                       "photo3": (s["robustness"][m].get("photo_s3") or {}).get("acc"),
                       "clean": s["robustness"][m]["clean"]["acc"],
                       "overall": s["leaderboard"][m]["overall"]["acc"]})
    data = {"models": [short(m) for m in models], "counts": man["counts"], "versions": man["versions"],
            "core_n": s["leaderboard"][models[0]]["overall"]["n"], "spent": s["spent_usd"],
            "board": board, "danger": danger, "paired": s["paired"], "ecgs": ecgs}
    (out / "data.json").write_text(json.dumps(data))
    print(f"{len(ecgs)} ECGs, {sum(len(e['images']) for e in ecgs)} images, "
          f"{sum(len(e['questions']) for e in ecgs)} questions -> {out}/data.json")


if __name__ == "__main__":
    main()
