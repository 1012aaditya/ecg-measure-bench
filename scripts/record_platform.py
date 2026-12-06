"""Record a narrated walkthrough of the Explorer (real browser, real clicks) as an MP4.

Needs the app served locally (python -m http.server 8765 --directory platform) and
Google Chrome installed (Playwright drives it; no browser download). Each step's
narration is spoken with macOS `say`; the step lasts as long as its narration, a
visible cursor glides to every click, and captions show at the bottom.

Usage: python -m scripts.record_platform --url http://localhost:8765 --out docs/demo/platform_demo.mp4
"""
from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import tempfile
from pathlib import Path

VOICE, RATE = "Samantha", 190
W, H = 1920, 1080

OVERLAY = """
(() => {
  if (document.getElementById('demo-cursor')) return;
  const c = document.createElement('div');
  c.id = 'demo-cursor';
  c.style.cssText = 'position:fixed;left:960px;top:540px;width:22px;height:22px;border-radius:50%;background:rgba(255,255,255,.9);'
    + 'box-shadow:0 0 0 3px rgba(240,113,103,.9),0 4px 14px rgba(0,0,0,.5);z-index:99999;pointer-events:none;transform:translate(-50%,-50%);'
    + 'transition:left .7s cubic-bezier(.2,.7,.2,1),top .7s cubic-bezier(.2,.7,.2,1),transform .15s';
  document.body.appendChild(c);
  const cap = document.createElement('div');
  cap.id = 'demo-caption';
  cap.style.cssText = 'position:fixed;left:50%;bottom:28px;transform:translateX(-50%);max-width:1400px;padding:12px 22px;border-radius:12px;'
    + 'background:rgba(8,14,17,.88);color:#eef3f2;font:500 24px/1.35 -apple-system,Inter,sans-serif;text-align:center;z-index:99998;'
    + 'border:1px solid rgba(255,255,255,.12);pointer-events:none';
  document.body.appendChild(cap);
  const st = document.createElement('style');   // keep the caption strip clear of the workbench
  st.textContent = '.bench{height:calc(100vh - 250px)!important} main{padding-bottom:140px!important}';
  document.head.appendChild(st);
})();
"""

# (narration, [actions]); an action is (kind, arg): goto-hash, click (css), wait (ms), scroll (px)
STEPS = [
    ("This is the E C G Measure Bench explorer. The leaderboard shows three Claude models answering the same "
     "thirteen hundred questions, with a ninety five percent interval for every measurement.",
     [("hash", "leaderboard"), ("wait", 600), ("move", "#board tbody tr:nth-child(5)")]),
    ("Heart rate is nearly solved. Q T c is much harder, and the grey line under each score shows accuracy "
     "only where answering the textbook normal value would be wrong.",
     [("move", "#board tbody tr:nth-child(5) td:nth-child(4)"), ("wait", 900), ("move", "#board tbody tr:nth-child(3) td:nth-child(2)")]),
    ("Open the explorer. Every E C G here is synthetic, so its intervals are known exactly. "
     "This one is atrial fibrillation.",
     [("click", "#nav-explorer"), ("wait", 700), ("click", "#ecg-ecg_000094")]),
    ("Each E C G comes as several images: the clean printout, a print variant, a noisy signal, and a phone photo.",
     [("click", "#thumbs .thumb:nth-child(2)"), ("wait", 1300), ("click", "#thumbs .thumb:nth-child(3)"), ("wait", 1300),
      ("click", "#thumbs .thumb:nth-child(4)"), ("wait", 900), ("click", "#thumbs .thumb:nth-child(1)")]),
    ("Click to zoom into the trace.",
     [("click", "#stage"), ("wait", 2200), ("click", "#stage")]),
    ("Now the question. In atrial fibrillation there are no P waves, so the P R interval can't be measured. "
     "Haiku and Opus say so. Sonnet reports one hundred and sixty milliseconds, the textbook normal.",
     [("click", "#q-ecg_000094_base-pr_ms"), ("wait", 1500), ("move", "#detail-ecg_000094_base-pr_ms .reply:nth-of-type(3)")]),
    ("Every model's reasoning is kept, so you can see how it reached its answer.",
     [("click", "#why-ecg_000094_base-pr_ms-2 summary"), ("wait", 2500)]),
    ("This printout carries a machine measurement line, and one printed value is deliberately wrong: a P R of two fifty. "
     "The true value is one seventy two. Sonnet copied the printed number.",
     [("click", "#ecg-ecg_000010"), ("wait", 900), ("click", "#q-ecg_000010_ann_trap-pr_ms"), ("wait", 1200), ("click", "#stage"), ("wait", 1600), ("click", "#stage")]),
    ("A long Q T: the verified Q T c is five hundred and four milliseconds, a drug safety threshold. "
     "Haiku gets it, Sonnet is close, and Opus reports two seventy five.",
     [("click", "#ecg-ecg_000117"), ("wait", 900), ("click", "#q-ecg_000117_base-qtc_f_ms"), ("wait", 1500)]),
    ("Filter by rhythm to browse heart block, P V Cs or bundle branch block.",
     [("click", ".chip[data-rhythm='bbb']"), ("wait", 900), ("click", "#ecglist .ecg:nth-child(1)"), ("wait", 1200),
      ("click", ".chip[data-rhythm='mobitz1']"), ("wait", 900), ("click", "#ecglist .ecg:nth-child(1)"), ("wait", 800)]),
    ("The failures view collects the answers that matter clinically: prolonged Q T c called normal, "
     "P R intervals reported in atrial fibrillation, and wrong printed values copied instead of measured.",
     [("click", "#nav-failures"), ("wait", 1200), ("move", "#fail-af_pr"), ("wait", 1200), ("move", "#fail-trap_copy")]),
    ("And every answer is verified twice: by the generator that made the E C G, and by a classical vision pipeline "
     "that re-measures it from its pixels. No language model ever writes the answer key.",
     [("click", "#nav-method"), ("wait", 1200), ("move", ".method div:nth-child(4)"), ("wait", 1000), ("move", ".method div:nth-child(5)")]),
    ("E C G Measure Bench. Verified measurements, controllable difficulty, and failures that matter clinically.",
     [("click", "#nav-leaderboard"), ("wait", 600)]),
]


def say(text, path):
    subprocess.run(["say", "-v", VOICE, "-r", str(RATE), "-o", str(path), text], check=True)
    out = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], text=True)
    return float(out)


async def move_to(page, sel):
    box = await page.locator(sel).first.bounding_box()
    if not box:
        return None
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    await page.evaluate(f"(() => {{ const c = document.getElementById('demo-cursor'); c.style.left = '{x}px'; c.style.top = '{y}px'; }})()")
    await page.wait_for_timeout(750)
    return x, y


SPOKEN = [("E C G", "ECG"), ("Q T c", "QTc"), ("Q T", "QT"), ("P R", "PR"), ("P V Cs", "PVCs"), ("P waves", "P waves")]


def caption_text(narration: str) -> str:
    """Narration spells abbreviations out for the voice; captions show them normally."""
    for a, b in SPOKEN:
        narration = narration.replace(a, b)
    return narration


async def run_step(page, caption, actions):
    await page.evaluate(f"document.getElementById('demo-caption').textContent = {json.dumps(caption_text(caption))}")
    for kind, arg in actions:
        if kind == "hash":
            await page.evaluate(f"location.hash = '{arg}'")
            await page.wait_for_timeout(300)
        elif kind == "wait":
            await page.wait_for_timeout(arg)
        elif kind == "move":
            await move_to(page, arg)
        elif kind == "click":
            await page.locator(arg).first.scroll_into_view_if_needed()
            await move_to(page, arg)
            await page.evaluate("document.getElementById('demo-cursor').style.transform = 'translate(-50%,-50%) scale(.7)'")
            await page.locator(arg).first.click()
            await page.wait_for_timeout(150)
            await page.evaluate("document.getElementById('demo-cursor').style.transform = 'translate(-50%,-50%) scale(1)'")
            await page.wait_for_timeout(350)


async def record(url, work: Path, durations):
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel="chrome", headless=True)
        ctx = await browser.new_context(viewport={"width": W, "height": H}, record_video_dir=str(work),
                                        record_video_size={"width": W, "height": H}, device_scale_factor=1)
        page = await ctx.new_page()
        t0 = asyncio.get_event_loop().time()
        await page.goto(f"{url}/#leaderboard")
        await page.wait_for_selector("body[data-ready='1']")
        await page.evaluate(OVERLAY)
        await page.wait_for_timeout(400)
        start = asyncio.get_event_loop().time() - t0          # where the narration starts in the video
        starts = []
        for (cap, actions), dur in zip(STEPS, durations):
            s0 = asyncio.get_event_loop().time()
            starts.append(s0 - t0)
            await run_step(page, cap, actions)
            left = dur - (asyncio.get_event_loop().time() - s0)
            if left > 0:
                await page.wait_for_timeout(int(left * 1000))
        await page.wait_for_timeout(800)
        video = await page.video.path()
        await ctx.close()
        await browser.close()
    return Path(video), start, starts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8765")
    ap.add_argument("--out", default="docs/demo/platform_demo.mp4")
    ap.add_argument("--skip", default="", help="comma list of step numbers to leave out (0-based), e.g. 4,9 for a shorter tour")
    ap.add_argument("--no-outro", action="store_true", help="leave out the closing line (when another video adds its own)")
    a = ap.parse_args()
    global STEPS
    skip = {int(x) for x in a.skip.split(",") if x.strip()}
    if a.no_outro:
        skip.add(len(STEPS) - 1)
    STEPS = [st for i, st in enumerate(STEPS) if i not in skip]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="ecgplat_"))
    durs, auds = [], []
    for i, (text, _) in enumerate(STEPS):
        p = work / f"n{i}.aiff"
        durs.append(say(text, p) + 0.9)       # a little air after each line
        auds.append(p)
    video, start, starts = asyncio.run(record(a.url, work, durs))
    # narration track: each line placed at its step's start time (relative to the trimmed start)
    inputs, filt = [], []
    for i, (p, st) in enumerate(zip(auds, starts)):
        inputs += ["-i", str(p)]
        ms = int(max(0.0, st - start) * 1000) + 200
        filt.append(f"[{i}:a]adelay={ms}|{ms}[a{i}]")
    mix = "".join(f"[a{i}]" for i in range(len(auds))) + f"amix=inputs={len(auds)}:normalize=0[aout]"
    narr = work / "narration.m4a"
    subprocess.run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(filt) + ";" + mix, "-map", "[aout]",
                    "-c:a", "aac", "-b:a", "160k", str(narr)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["ffmpeg", "-y", "-ss", f"{start:.2f}", "-i", str(video), "-i", str(narr),
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-r", "30", "-c:a", "copy", "-shortest", str(out)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (out.with_suffix(".txt")).write_text("\n\n".join(t for t, _ in STEPS) + "\n")
    dur = subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)], text=True)
    print(f"{out}  {float(dur):.0f} s, {len(STEPS)} steps")


if __name__ == "__main__":
    main()
