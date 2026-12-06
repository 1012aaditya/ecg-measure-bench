"""Introduction video (< 3 min): problem, competition, solution, live platform demo, close.

Slides are drawn like scripts/make_video.py and narrated with macOS `say`; the live demo
is a recording made by scripts/record_platform.py (run it first, e.g. with --skip 4,9
--no-outro). Everything is re-encoded to one 1920x1080 / 30 fps / AAC file.

Usage: python -m scripts.make_intro_video --data data/v1 --demo docs/demo/platform_demo_short.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from matplotlib import patches

from scripts.make_video import (fig, text, img_ax, save, short, pct, STRIP, VOICE,
                                BG, FG, MUTED, ACCENT, GOOD, BAD)

RATE = 192


def problem(imgs):
    def draw(p):
        f = fig()
        text(f, 0.05, 0.90, "The problem", 24, ACCENT, "bold")
        text(f, 0.05, 0.84, "A long QT interval decides\nwhether a drug is safe", 50, FG, "bold")
        text(f, 0.05, 0.54, "• Hundreds of common drugs prolong QT.\n• Vision models are now asked to read ECG images.\n"
                             "• A model that answers \"normal\" from habit,\n  instead of measuring, sends a patient\n  with a dangerous QT home with the drug.",
             24, MUTED)
        img_ax(f, [0.52, 0.16, 0.45, 0.66], imgs / "images/ecg_000005_base.png", STRIP, None)
        text(f, 0.52, 0.14, "Lead II rhythm strip: QT runs from QRS onset to the end of the T wave", 17, MUTED)
        save(f, p)
    say = ("Before many common drugs are prescribed, someone has to measure the Q T interval on an E C G. "
           "Vision models now read E C G images. But a model that answers normal from habit, instead of measuring, "
           "sends a patient with a dangerously long Q T home with the drug.")
    return draw, say


def competition():
    rows = [("", "Existing ECG benchmarks", "ECG-Measure Bench"),
            ("ECGs", "Real recordings", "Synthetic, 3D heart model"),
            ("Answer key", "Diagnosis labels", "Exact intervals (ms)"),
            ("Can it check a measurement?", "No exact ground truth", "Yes, verified twice"),
            ("Difficulty", "Fixed", "Rhythm, print, noise, photo"),
            ("Knowing when to stop", "Not tested", "Unmeasurable items, traps")]

    def draw(p):
        f = fig()
        text(f, 0.05, 0.90, "The competition", 24, ACCENT, "bold")
        text(f, 0.05, 0.84, "Benchmarks today ask for a diagnosis,\nnot a measurement", 46, FG, "bold")
        text(f, 0.05, 0.62, "e.g. ECGBench, ECG-Reasoning-Benchmark", 20, MUTED)
        y0, rh = 0.52, 0.075
        xs = (0.05, 0.36, 0.66)
        for i, row in enumerate(rows):
            y = y0 - i * rh
            if i == 0:
                for x, c in zip(xs, row):
                    text(f, x, y, c, 21, MUTED, "bold")
                continue
            f.patches.append(patches.Rectangle((0.04, y - rh + 0.012), 0.92, rh - 0.008, transform=f.transFigure,
                                               facecolor="#13232a" if i % 2 else BG, edgecolor="none"))
            text(f, xs[0], y - 0.015, row[0], 21, FG)
            text(f, xs[1], y - 0.015, row[1], 21, MUTED)
            text(f, xs[2], y - 0.015, row[2], 21, GOOD, "bold")
        save(f, p)
    say = ("Existing E C G benchmarks use real recordings labelled with a diagnosis. Nobody knows the exact intervals "
           "of a real E C G, so they can't check a measurement, can't dial up difficulty, and don't test whether a model "
           "knows when a value can't be measured.")
    return draw, say


def solution(c, imgs):
    def draw(p):
        f = fig()
        text(f, 0.05, 0.90, "Our solution", 24, ACCENT, "bold")
        text(f, 0.05, 0.84, "ECG-Measure Bench", 50, FG, "bold")
        steps = ["Generate\nexact ECG", "Print &\nphotograph", "Re-measure\nfrom pixels", "Keep only if\nboth agree"]
        for i, st in enumerate(steps):
            x = 0.05 + i * 0.12
            f.patches.append(patches.FancyBboxPatch((x, 0.54), 0.105, 0.15, boxstyle="round,pad=0.008", transform=f.transFigure,
                                                    facecolor="#16262c", edgecolor=ACCENT if i == 3 else "#35505a", lw=2))
            text(f, x + 0.0525, 0.615, st, 17, FG, ha="center", va="center")
        stats = [(f"{c['ecgs']:,}", "ECGs"), (f"{c['images']:,}", "images"), (f"{c['questions']:,}", "questions"),
                 ("9", "rhythms")]
        for i, (big, small) in enumerate(stats):
            x = 0.05 + i * 0.12
            text(f, x, 0.44, big, 34, FG, "bold")
            text(f, x, 0.37, small, 17, MUTED)
        text(f, 0.05, 0.24, "No language model ever writes or checks an answer key.", 22, GOOD)
        for k, (fn, cr) in enumerate([("ecg_000016_base.png", STRIP), ("ecg_000021_ann_trap.png", None), ("ecg_000018_photo_s3.jpg", None)]):
            img_ax(f, [0.56, 0.62 - k * 0.27, 0.40, 0.24], imgs / f"images/{fn}", cr, None)
        save(f, p)
    say = (f"E C G Measure Bench generates synthetic twelve lead E C Gs with exactly known intervals, then prints, "
           f"distorts and photographs them. Every answer is verified twice, by the generator and by re-measuring the pixels. "
           f"{c['ecgs']:,} E C Gs, {c['images']:,} images, and {c['questions']:,} questions, including traps and questions "
           f"with no measurable answer.")
    return draw, say


def transition():
    def draw(p):
        f = fig()
        text(f, 0.5, 0.58, "Live demo", 64, FG, "bold", ha="center")
        text(f, 0.5, 0.45, "The ECG-Measure Bench Explorer: real questions, real model answers", 26, MUTED, ha="center")
        save(f, p)
    return draw, "Here is the platform."


def close(s):
    models = s["models"]
    qtc = sorted(s["leaderboard"][m]["T4:qtc_f_ms"]["acc"] for m in models)
    worst_long = max(s["danger"][m]["prolonged_qtc_called_normal"]["rate"] for m in models)

    def draw(p):
        f = fig()
        text(f, 0.5, 0.74, "ECG-Measure Bench", 60, FG, "bold", ha="center")
        text(f, 0.5, 0.60, "Can a vision model measure an ECG?", 30, MUTED, ha="center")
        text(f, 0.5, 0.44, f"QTc accuracy {pct(qtc[0])}–{pct(qtc[-1])}  ·  up to {pct(worst_long)} of prolonged QTc called normal",
             26, FG, ha="center")
        text(f, 0.5, 0.34, f"{len(models)} Claude models · {s['leaderboard'][models[0]]['overall']['n']:,} identical questions · "
                           "paired tests", 20, MUTED, ha="center")
        text(f, 0.5, 0.20, "Verified measurements · controllable difficulty · failures that matter clinically", 22, GOOD, ha="center")
        save(f, p)
    say = (f"Across three Claude models, Q T c accuracy ranged from {pct(qtc[0])} to {pct(qtc[-1])}, and up to "
           f"{pct(worst_long)} of prolonged Q T cs were reported as normal. E C G Measure Bench: can a vision model measure an E C G?")
    return draw, say


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def slide_clip(draw, line, work: Path, i: int) -> Path:
    png, aiff, mp4 = work / f"i{i}.png", work / f"i{i}.aiff", work / f"i{i}.mp4"
    draw(png)
    run(["say", "-v", VOICE, "-r", str(RATE), "-o", str(aiff), line])
    run(["ffmpeg", "-y", "-loop", "1", "-i", str(png), "-i", str(aiff), "-filter_complex",
         "[1:a]adelay=300|300,apad=pad_dur=0.6,aresample=48000,aformat=channel_layouts=stereo[a];"
         "[0:v]scale=3840:2160,zoompan=z='min(zoom+0.0002,1.03)':d=1:s=1920x1080:fps=30,format=yuv420p,setsar=1[v]",
         "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-crf", "20", "-c:a", "aac", "-b:a", "160k", "-shortest", str(mp4)])
    return mp4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/v1")
    ap.add_argument("--images", default="data/sample")
    ap.add_argument("--demo", default="docs/demo/platform_demo_short.mp4")
    ap.add_argument("--out", default="docs/demo/ecg_measure_bench_intro.mp4")
    a = ap.parse_args()
    data, imgs, out = Path(a.data), Path(a.images), Path(a.out)
    s = json.loads((data / "results" / "summary.json").read_text())
    man = json.loads((data / "MANIFEST.json").read_text())
    work = Path(tempfile.mkdtemp(prefix="ecgintro_"))
    parts, lines = [], []
    for i, (draw, line) in enumerate([problem(imgs), competition(), solution(man["counts"], imgs), transition()]):
        parts.append(slide_clip(draw, line, work, i))
        lines.append(line)
    demo = work / "demo.mp4"
    run(["ffmpeg", "-y", "-i", a.demo, "-vf", "scale=1920:1080,fps=30,format=yuv420p,setsar=1",
         "-af", "aresample=48000,aformat=channel_layouts=stereo", "-c:v", "libx264", "-crf", "20", "-c:a", "aac", "-b:a", "160k", str(demo)])
    parts.append(demo)
    lines.append(Path(a.demo).with_suffix(".txt").read_text() if Path(a.demo).with_suffix(".txt").exists() else "[platform demo]")
    draw, line = close(s)
    parts.append(slide_clip(draw, line, work, 9))
    lines.append(line)
    ins = sum((["-i", str(p)] for p in parts), [])
    n = len(parts)
    concat = "".join(f"[{i}:v][{i}:a]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][a]"
    run(["ffmpeg", "-y", *ins, "-filter_complex", concat, "-map", "[v]", "-map", "[a]",
         "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", str(out)])
    out.with_suffix(".txt").write_text("\n\n".join(lines) + "\n")
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)], text=True))
    print(f"{out}  {dur:.0f} s ({int(dur // 60)}:{int(dur % 60):02d}), {n} parts")


if __name__ == "__main__":
    main()
