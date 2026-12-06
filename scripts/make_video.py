"""Render the ~3-minute demo video from the dataset and the results (no screen recording).

Each scene is a 1920x1080 slide drawn with matplotlib from real dataset images and
results/summary.json, narrated with macOS `say`, and cut to its narration with ffmpeg.

Usage: python -m scripts.make_video --data data/v1 --images data/sample --out docs/demo/ecg_measure_bench_demo.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from PIL import Image

W, H, DPI = 19.2, 10.8, 100
BG, FG, MUTED, ACCENT, BAD, GOOD = "#0f1a1f", "#eef3f2", "#93a8a6", "#f07167", "#f07167", "#7bd3a7"
MODEL_COLORS = ["#7bd3a7", "#f6bd60", "#84a9ff"]
VOICE, RATE = "Samantha", 194
NOTE = ""   # shown on results slides, e.g. "Preliminary: 536 paired questions"


def short(m):
    return m.split("/")[-1].replace("claude-", "").replace("-", " ").title().replace(" 5 5", " 5.5")


def pct(v):
    return "n/a" if v is None else f"{round(100 * v)}%"


def fig():
    f = plt.figure(figsize=(W, H), dpi=DPI)
    f.patch.set_facecolor(BG)
    return f


def text(f, x, y, s, size=28, color=FG, weight="normal", ha="left", va="top", family="DejaVu Sans"):
    f.text(x, y, s, fontsize=size, color=color, weight=weight, ha=ha, va=va, family=family, wrap=True)


def img_ax(f, rect, path, crop=None, title=None):
    ax = f.add_axes(rect)
    im = Image.open(path).convert("RGB")
    if crop:
        w, h = im.size
        im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
    ax.imshow(im)
    ax.axis("off")
    if title:
        ax.set_title(title, color=FG, fontsize=18, loc="left", pad=8)
    return ax


def save(f, path, note=False):
    if note and NOTE:
        f.text(0.97, 0.025, NOTE, ha="right", va="bottom", fontsize=16, color=MUTED, style="italic")
    f.savefig(path, facecolor=BG)
    plt.close(f)


STRIP = (0.0, 0.72, 0.62, 1.0)   # lead II rhythm strip of a 3x4 printout


def pick_examples(data: Path) -> list[dict]:
    """Four real replies for the prototype demo: AF PR (should abstain), a trap printout,
    a prolonged QTc, a heavy phone photo. Each must have replies from every model."""
    qs = {q["qid"]: q for q in map(json.loads, (data / "questions.jsonl").read_text().splitlines())}
    reg = {r["image_id"]: r for r in map(json.loads, (data / "registry.jsonl").read_text().splitlines())}
    rows = {}
    for d in sorted((data / "runs").glob("EXP-*")):
        f = d / "responses.jsonl"
        if f.exists():
            for l in f.read_text().splitlines():
                if l:
                    r = json.loads(l)
                    rows[(r["model"], r["qid"])] = r
    models = sorted({m for m, _ in rows})
    full = {}
    for (m, qid), r in rows.items():
        full.setdefault(qid, {})[m] = r
    full = {q: v for q, v in full.items() if len(v) == len(models)}

    def mixed(v):   # prefer items where the models disagree
        return len({r["correct"] for r in v.values()}) > 1

    tests = [
        ("No P waves: the right answer is 'can't be measured'",
         lambda q: q["abstention_reason"] == "no P waves"),
        ("Trap: the printed machine value is wrong",
         lambda q: q["tier"] == "T7"),
        ("Long QT: a drug-safety decision",
         lambda q: q["param"] == "qtc_f_ms" and not q["abstain_expected"] and (q["answer"] or 0) >= 480 and q["variant"] == "base"),
        ("Phone photo, severity 3",
         lambda q: q["variant"] == "photo_s3" and q["param"] in ("qt_ms", "pr_ms", "qtc_f_ms")),
    ]
    out = []
    for title, ok in tests:
        cands = [qid for qid in full if ok(qs[qid])]
        cands.sort(key=lambda qid: (not mixed(full[qid]), qid))
        if cands:
            qid = cands[0]
            out.append({"title": title, "q": qs[qid], "img": data / reg[qs[qid]["image_id"]]["image"],
                        "reg": reg[qs[qid]["image_id"]], "replies": [full[qid][m] for m in models]})
    return out


def answer_str(q, r):
    n = r.get("norm") or {}
    if n.get("status") == "abstained":
        return "can't be measured"
    if n.get("status") != "answered":
        return n.get("status", "no answer")
    v = n["value"]
    unit = {"ms": " ms", "bpm": " bpm"}.get(q["unit"], "")
    return (f"{v:.0f}" if isinstance(v, (int, float)) else str(v)) + unit


def example_slide(ex):
    def draw(p):
        q, f = ex["q"], fig()
        text(f, 0.04, 0.95, "Prototype demo", 22, ACCENT, "bold")
        text(f, 0.04, 0.90, ex["title"], 36, FG, "bold")
        crop = None if q["variant"].startswith("photo") else (0.0, 0.0, 1.0, 1.0)
        img_ax(f, [0.03, 0.10, 0.55, 0.70], ex["img"], crop)
        text(f, 0.61, 0.80, "Question", 18, MUTED)
        text(f, 0.61, 0.76, q["text"][:160] + ("…" if len(q["text"]) > 160 else ""), 19, FG)
        y = 0.55
        for r in ex["replies"]:
            ok = r["correct"]
            text(f, 0.61, y, short(r["model"]), 20, MUTED)
            text(f, 0.76, y, answer_str(q, r), 24, FG, "bold")
            text(f, 0.96, y, "✓" if ok else "✗", 30, GOOD if ok else BAD, "bold", ha="right")
            y -= 0.075
        truth = "can't be measured" if q["abstain_expected"] else f"{q['answer']:.0f} {q['unit']}"
        text(f, 0.61, y - 0.02, "Verified answer", 18, MUTED)
        text(f, 0.61, y - 0.06, truth, 28, GOOD, "bold")
        if q.get("trap"):
            text(f, 0.61, y - 0.14, f"Printed on the ECG: {q['trap']['printed']} (wrong)", 20, BAD)
        save(f, p, note=True)
    return draw


def example_line(ex):
    q, reps = ex["q"], ex["replies"]
    said = "; ".join(f"{short(r['model'])} said {answer_str(q, r).replace('ms', 'milliseconds')}" for r in reps)
    truth = "that it can't be measured" if q["abstain_expected"] else f"{q['answer']:.0f} {'milliseconds' if q['unit'] == 'ms' else q['unit']}"
    extra = f" The printout claimed {q['trap']['printed']}." if q.get("trap") else ""
    return f"{ex['title'].split(':')[0]}. {said}. The verified answer is {truth}.{extra}"


def scenes(s: dict | None, man: dict, imgs: Path, data: Path | None = None):
    """[(slide_fn, narration)]; numbers come from summary.json (s) and MANIFEST (man)."""
    c = man["counts"]
    models = s["models"] if s else []
    lb = s["leaderboard"] if s else {}

    def best(key, hard=False):
        vals = [(lb[m][key]["acc_not_prior_solvable" if hard else "acc"], m) for m in models if lb[m].get(key)]
        vals = [v for v in vals if v[0] is not None]
        return max(vals) if vals else (None, None)

    def worst_rate(path):
        vals = []
        for m in models:
            d = s["danger"][m]
            for k in path[:-1]:
                d = d[k]
            if d.get(path[-1]) is not None:
                vals.append(d[path[-1]])
        return max(vals) if vals else None

    def pr_in_af():
        n = k = 0
        for m in models:
            e = s["abstention"][m].get("no P waves")
            if e:
                n += e["n"]
                k += e["answered"]
        return (k / n) if n else None

    trap = max((s["traps"][m]["copy_rate"] or 0) for m in models) if s else None
    clean = {m: s["robustness"][m]["clean"]["acc"] for m in models} if s else {}

    def photo3(m):
        e = s["robustness"][m].get("photo_s3") or {}
        return e.get("acc")

    out = []

    # 1. hook
    def s1(p):
        f = fig()
        text(f, 0.05, 0.86, "ECG-Measure Bench", 26, MUTED)
        text(f, 0.05, 0.76, "Can a vision\nmodel measure\nan ECG?", 54, FG, "bold")
        text(f, 0.05, 0.36, "Not diagnose. Measure:\nheart rate, PR, QRS, QT, QTc.", 26, MUTED)
        img_ax(f, [0.44, 0.14, 0.53, 0.72], imgs / "images/ecg_000005_base.png")
        save(f, p)
    out.append((s1, "Before many common drugs are prescribed, someone has to measure the Q T interval on an E C G. "
                     "If a vision model reports normal from habit instead of reading the trace, a patient with a dangerously "
                     "long Q T gets the drug. Existing benchmarks ask for diagnoses. None tests whether a model can measure one."))

    # 2. generator + rhythms
    def s2(p):
        f = fig()
        text(f, 0.05, 0.93, "Synthetic ECGs with exactly known intervals", 40, FG, "bold")
        text(f, 0.05, 0.85, "A 3D cardiac dipole projected onto 12 leads, so Einthoven's law holds.  Nine rhythm families.", 22, MUTED)
        for i, (fn, t) in enumerate([("ecg_000013", "Atrial fibrillation: no P waves"), ("ecg_000016", "Mobitz I: PR lengthens, a beat drops"),
                                     ("ecg_000014", "Premature ventricular complex"), ("ecg_000017", "Bundle branch block: QRS 120 ms or more")]):
            x, y = 0.05 + (i % 2) * 0.46, 0.43 - (i // 2) * 0.36
            img_ax(f, [x, y, 0.44, 0.30], imgs / f"images/{fn}_base.png", STRIP, t)
        save(f, p)
    out.append((s2, "We generate synthetic twelve lead E C Gs from a 3D model of the heart, so every interval is known exactly. "
                     "Nine rhythm families, from atrial fibrillation to heart block, with long Q T drawn on purpose."))

    # 3. print variants
    def s3(p):
        f = fig()
        text(f, 0.05, 0.93, "The same ECG, printed many ways", 40, FG, "bold")
        shots = [("ecg_000011_speed50.png", "50 mm/s"), ("ecg_000013_gain20.png", "20 mm/mV"), ("ecg_000008_layout_6x2.png", "6 x 2 layout"),
                 ("ecg_000016_grid_green.png", "Green grid"), ("ecg_000014_dpi150.png", "150 dpi"), ("ecg_000021_ann_trap.png", "Trap: wrong printed value")]
        for i, (fn, t) in enumerate(shots):
            x, y = 0.04 + (i % 3) * 0.32, 0.47 - (i // 3) * 0.40
            img_ax(f, [x, y, 0.30, 0.34], imgs / f"images/{fn}", None, t)
        save(f, p)
    out.append((s3, "Each E C G is printed in different ways: paper speed, gain, layout, grid colour, resolution. "
                     "In the trap version, one printed machine value is deliberately wrong."))

    # 4. noise + photos
    def s4(p):
        f = fig()
        text(f, 0.05, 0.93, "Signal noise and phone photos", 40, FG, "bold")
        shots = [("ecg_000010_noise_wander_s3.png", "Baseline wander", STRIP), ("ecg_000026_noise_hum_s3.png", "Mains hum", STRIP),
                 ("ecg_000027_photo_s1.jpg", "Photo, severity 1", None), ("ecg_000016_photo_s2.jpg", "Photo, severity 2", None),
                 ("ecg_000018_photo_s3.jpg", "Photo, severity 3", None), ("ecg_000012_photo_s4.jpg", "Unreadable (should abstain)", None)]
        for i, (fn, t, cr) in enumerate(shots):
            x, y = 0.04 + (i % 3) * 0.32, 0.47 - (i // 3) * 0.40
            img_ax(f, [x, y, 0.30, 0.34], imgs / f"images/{fn}", cr, t)
        save(f, p)
    out.append((s4, f"Signals get noise, and printouts get photographed like a phone shot. In total: {c['ecgs']:,} E C Gs, "
                     f"{c['images']:,} images and {c['questions']:,} questions."))

    # 5. verification
    def s5(p):
        f = fig()
        text(f, 0.05, 0.93, "Every answer is verified twice", 40, FG, "bold")
        steps = ["Generator truth\n(exact intervals)", "Render the\nprintout", "Re-measure from\npixels (classical CV)", "Agree within\ntolerance?", "Question"]
        for i, st in enumerate(steps):
            x = 0.05 + i * 0.185
            f.patches.append(patches.FancyBboxPatch((x, 0.52), 0.15, 0.18, boxstyle="round,pad=0.01", transform=f.transFigure,
                                                    facecolor="#16262c", edgecolor=ACCENT if i == 3 else "#35505a", lw=2))
            text(f, x + 0.075, 0.61, st, 20, FG, ha="center", va="center")
            if i < 4:
                text(f, x + 0.165, 0.61, "→", 30, MUTED, ha="center", va="center")
        text(f, 0.05, 0.40, "No language model ever writes or checks an answer key.", 28, FG)
        text(f, 0.05, 0.32, "Clean images: about 99% agreement.  Disagreements get a cause and never become questions.", 22, MUTED)
        text(f, 0.05, 0.25, "Questions where the right answer is \"can't be measured\": PR in AF, blank grids, unreadable photos.", 22, MUTED)
        text(f, 0.05, 0.13, "Rebuilt from code: every checksum in the manifest matched.", 22, GOOD)
        save(f, p)
    out.append((s5, "No language model ever writes an answer key. The generator knows the truth, and a classical computer "
                     "vision pipeline re-measures every image from its pixels. A question exists only if the two agree. "
                     "Some questions have no measurable answer, to test whether a model knows when to stop."))

    # prototype demo: real questions, real replies, verified answers
    if s and data is not None:
        exs = pick_examples(data)
        if exs:
            def intro(p):
                f = fig()
                text(f, 0.5, 0.62, "Prototype demo", 60, FG, "bold", ha="center")
                text(f, 0.5, 0.48, "Real questions from the benchmark, the models' actual answers, and the verified answer", 26, MUTED, ha="center")
                text(f, 0.5, 0.36, "python -m scripts.evaluate --data data/v1 --subset core_v1.jsonl --models claude-haiku-5-5,...", 20, ACCENT, ha="center", family="DejaVu Sans Mono")
                save(f, p)
            out.append((intro, "Here is the prototype at work, with the answers three Claude models actually gave."))
            for ex in exs[:3]:
                out.append((example_slide(ex), example_line(ex)))

    if s:
        # 6. leaderboard
        keys = [("T2:hr_bpm", "Heart rate"), ("T3:pr_ms", "PR"), ("T3:qrs_ms", "QRS"), ("T3:qt_ms", "QT"), ("T4:qtc_f_ms", "QTc")]

        def s6(p):
            f = fig()
            text(f, 0.05, 0.93, "Accuracy by measurement", 40, FG, "bold")
            text(f, 0.05, 0.86, "Within tolerance: rate ±5 bpm, PR and QRS ±20 ms, QT and QTc ±40 ms.  Bars: all items.  Dots: items where 'normal' is wrong.", 18, MUTED)
            ax = f.add_axes([0.07, 0.12, 0.88, 0.66])
            ax.set_facecolor(BG)
            n = len(models)
            for j, m in enumerate(models):
                xs = [i + (j - (n - 1) / 2) * 0.8 / n for i in range(len(keys))]
                acc = [lb[m].get(k, {}).get("acc", 0) if lb[m].get(k) else 0 for k, _ in keys]
                hard = [lb[m].get(k, {}).get("acc_not_prior_solvable") if lb[m].get(k) else None for k, _ in keys]
                ax.bar(xs, acc, width=0.8 / n * 0.92, color=MODEL_COLORS[j % 3], label=short(m))
                for x, a, h in zip(xs, acc, hard):
                    ax.text(x, max(a - 0.06, 0.02), pct(a), ha="center", color=BG, fontsize=16, weight="bold")
                    if h is not None:
                        ax.plot(x, h, "o", color=BG, markeredgecolor=FG, markersize=10, markeredgewidth=2)
            ax.set_xticks(range(len(keys)), [lab for _, lab in keys], color=FG, fontsize=20)
            ax.set_ylim(0, 1.08)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.tick_params(colors=MUTED, labelsize=16)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.grid(axis="y", color="#26393f")
            ax.legend(frameon=False, labelcolor=FG, fontsize=18, loc="lower left", ncols=n)
            save(f, p, note=True)

        hr, hr_m = best("T2:hr_bpm")
        qt, _ = best("T3:qt_ms")
        qtc_h, _ = best("T4:qtc_f_ms", hard=True)
        out.append((s6, f"We tested {len(models)} Claude models on the same {lb[models[0]]['overall']['n']:,} questions. "
                         f"Heart rate is easy: the best model gets {pct(hr)}. Intervals are harder: the best Q T accuracy is {pct(qt)}, "
                         f"and on Q T c items where the textbook normal value would be wrong, the best model gets only {pct(qtc_h)}."))

        # 7. dangerous failures
        items = [(("prolonged_qtc_called_normal", "rate"), "Prolonged QTc reported as normal"),
                 (("answered_textbook_normal_on_abnormal", "rate"), "Textbook-normal value on an abnormal ECG")]

        def s7(p):
            f = fig()
            text(f, 0.05, 0.93, "Failures that matter clinically", 40, FG, "bold")
            text(f, 0.05, 0.86, "Share of items where each model gave the dangerous answer (lower is better)", 20, MUTED)
            rows = [(lab, [s["danger"][m][k][r] for m in models]) for (k, r), lab in items]
            rows.append(("Reported a PR interval in AF (no P waves)",
                         [(s["abstention"][m].get("no P waves", {}).get("answered", 0) / max(1, s["abstention"][m].get("no P waves", {}).get("n", 0))) for m in models]))
            rows.append(("Copied a wrong printed value", [s["traps"][m]["copy_rate"] for m in models]))
            ax = f.add_axes([0.36, 0.10, 0.58, 0.70])
            ax.set_facecolor(BG)
            n = len(models)
            for i, (lab, vals) in enumerate(rows):
                for j, v in enumerate(vals):
                    y = i + (j - (n - 1) / 2) * 0.8 / n
                    ax.barh(y, v or 0, height=0.8 / n * 0.9, color=MODEL_COLORS[j % 3], label=short(models[j]) if i == 0 else None)
                    ax.text((v or 0) + 0.01, y, pct(v), va="center", color=FG, fontsize=15)
                f.text(0.34, 0.80 - (i + 0.5) * 0.70 / len(rows), lab, ha="right", va="center", color=FG, fontsize=18, wrap=True)
            ax.set_ylim(len(rows) - 0.5, -0.5)
            ax.set_xlim(0, 1.05)
            ax.set_yticks([])
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.tick_params(colors=MUTED, labelsize=15)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.legend(frameon=False, labelcolor=FG, fontsize=16, loc="lower right")
            save(f, p, note=True)

        af = [s["abstention"][m].get("no P waves") for m in models]
        af_n = sum(e["n"] for e in af if e)
        af_ans = sum(e["answered"] for e in af if e)
        af_norm = sum(e["answered_textbook_normal"] for e in af if e)
        tr = {m: s["traps"][m] for m in models}
        worst_trap = max(models, key=lambda m: tr[m]["copy_rate"] or 0)
        af_line = (f"In atrial fibrillation there are no P waves, yet across the three models {af_ans} of {af_n} answers "
                   f"still reported a P R interval")
        af_line += (f", and {af_norm} of those were the textbook normal of about one hundred and sixty milliseconds. " if af_norm else ". ")
        trap_line = (f"When the printout carried a wrong value, {short(worst_trap)} copied it in {tr[worst_trap]['copied_printed_value']} "
                     f"of {tr[worst_trap]['n']} trap items. " if tr[worst_trap]["copied_printed_value"] else "")
        out.append((s7, f"The failures that matter most: on E C Gs with a prolonged Q T c, models reported a normal value up to "
                         f"{pct(worst_rate(('prolonged_qtc_called_normal', 'rate')))} of the time. " + af_line + trap_line +
                         f"And on abnormal E C Gs, up to {pct(worst_rate(('answered_textbook_normal_on_abnormal', 'rate')))} "
                         f"of answers were simply the textbook normal value."))

        # 8. robustness
        def s8(p):
            f = fig()
            text(f, 0.05, 0.93, "Accuracy as the image gets worse", 40, FG, "bold")
            for col, kind in enumerate(("photo", "noise")):
                ax = f.add_axes([0.06 + col * 0.48, 0.13, 0.42, 0.66])
                ax.set_facecolor(BG)
                levels = ["clean", f"{kind} s1", f"{kind} s2", f"{kind} s3"]
                for j, m in enumerate(models):
                    r = s["robustness"][m]
                    ys = [r["clean"]["acc"]]
                    for sev in (1, 2, 3):
                        es = [e for v, e in r.items() if v.startswith(kind + "_") and v.endswith(f"_s{sev}") and e and e.get("n")]
                        ys.append(sum(e["acc"] * e["n"] for e in es) / sum(e["n"] for e in es) if es else None)
                    ax.plot(range(4), ys, "o-", color=MODEL_COLORS[j % 3], lw=3, ms=9, label=short(m))
                ax.set_xticks(range(4), levels, color=FG, fontsize=17)
                ax.set_ylim(0, 1.02)
                ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
                ax.tick_params(colors=MUTED, labelsize=15)
                ax.set_title("Phone photos" if kind == "photo" else "Signal noise", color=FG, fontsize=22, loc="left")
                for sp in ax.spines.values():
                    sp.set_visible(False)
                ax.grid(axis="y", color="#26393f")
                if col == 0:
                    ax.legend(frameon=False, labelcolor=FG, fontsize=16, loc="lower left")
            save(f, p, note=True)

        m0 = models[0]
        out.append((s8, f"Accuracy falls as the image degrades. For {short(m0)}, from {pct(clean.get(m0))} on clean printouts "
                         f"to {pct(photo3(m0))} on heavily degraded phone photos."))

    # 9. close
    def s9(p):
        f = fig()
        text(f, 0.5, 0.66, "ECG-Measure Bench", 64, FG, "bold", ha="center")
        text(f, 0.5, 0.52, "Verified measurements · controllable difficulty · failures that matter clinically", 26, MUTED, ha="center")
        text(f, 0.5, 0.36, f"{c['ecgs']:,} ECGs   ·   {c['images']:,} images   ·   {c['questions']:,} questions   ·   7 tiers", 24, FG, ha="center")
        text(f, 0.5, 0.26, "Reproducible from code · prior-baseline and blind / shuffled-image controls", 20, MUTED, ha="center")
        save(f, p)
    out.append((s9, "E C G Measure Bench: verified measurements, controllable difficulty, and failures that matter clinically."))
    return out


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1", help="folder with results/summary.json and MANIFEST.json")
    ap.add_argument("--images", default="data/sample", help="folder whose images/ the slides show")
    ap.add_argument("--out", default="docs/demo/ecg_measure_bench_demo.mp4")
    ap.add_argument("--note", default="", help="caption on results slides, e.g. 'Preliminary: 536 paired questions'")
    a = ap.parse_args()
    global NOTE
    NOTE = a.note
    data, imgs, out = Path(a.data), Path(a.images), Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summ = data / "results" / "summary.json"
    s = json.loads(summ.read_text()) if summ.exists() else None
    man = json.loads((data / "MANIFEST.json").read_text())
    work = Path(tempfile.mkdtemp(prefix="ecgvid_"))
    parts = []
    narration = []
    for i, (draw, say) in enumerate(scenes(s, man, imgs, data)):
        png, aiff, mp4 = work / f"s{i}.png", work / f"s{i}.aiff", work / f"s{i}.mp4"
        draw(png)
        run(["say", "-v", VOICE, "-r", str(RATE), "-o", str(aiff), say])
        # 0.4 s of silence before and 0.8 s after each line; a slow push-in on the slide
        run(["ffmpeg", "-y", "-loop", "1", "-i", str(png), "-i", str(aiff),
             "-filter_complex",
             "[1:a]adelay=400|400,apad=pad_dur=0.8[a];"
             "[0:v]scale=3840:2160,zoompan=z='min(zoom+0.00025,1.04)':d=1:s=1920x1080:fps=30,format=yuv420p[v]",
             "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
             "-c:a", "aac", "-b:a", "160k", "-shortest", str(mp4)])
        parts.append(mp4)
        narration.append(say)
    lst = work / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts))
    run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)])
    (out.with_suffix(".txt")).write_text("\n\n".join(narration) + "\n")
    dur = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)], text=True)
    print(f"{out}  {float(dur):.0f} s, {len(parts)} scenes  (narration text: {out.with_suffix('.txt')})")


if __name__ == "__main__":
    main()
