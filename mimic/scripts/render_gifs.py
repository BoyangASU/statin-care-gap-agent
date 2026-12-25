"""Render the showcase page's animations to GIFs (for the README, slides and talks).

Opens the built page (docs/index.html) in headless Chromium, switches off its own playback
(window.ANIM_MANUAL), and steps each animation frame by frame:

  gate.gif        the hand-off gate, fixed rule vs learned critic (window.ANIM.gate.render(t))
  learn.gif       wrong automated decisions as the critic gets more training data (ANIM.learn)
  interview.gif   the learned interview policy on the hidden care-gap Demo scenario, step by step,
                  with the predicted risk of stopping (ANIM.iv)

Everything drawn comes from the page itself, so the GIFs carry the same data as the page: aggregates from
full MIMIC-IV, transcripts only from the open Demo.
Needs playwright (with a Chromium) and Pillow, which the project's own environment does not include:

    pip install playwright pillow && playwright install chromium-headless-shell
    python mimic/scripts/render_gifs.py docs/index.html docs/media [--fps 12] [--scheme light]
"""
from __future__ import annotations

import argparse
import asyncio
import io
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright


def save_gif(frames: list[Image.Image], durations: list[int], out: Path, colors: int = 96):
    keep, dur = [], []                                  # merge runs of identical frames
    for f, d in zip(frames, durations):
        if keep and f.tobytes() == keep[-1].tobytes():
            dur[-1] += d
        else:
            keep.append(f); dur.append(d)
    frames, durations = keep, dur
    pal = [f.convert("RGB").quantize(colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durations, loop=0, optimize=True, disposal=1)
    print(f"{out}: {len(frames)} frames, {sum(durations) / 1000:.1f} s, {out.stat().st_size / 1e6:.1f} MB")


async def shot(el_or_page, **kw) -> Image.Image:
    return Image.open(io.BytesIO(await el_or_page.screenshot(**kw)))


async def canvas_gif(pg, name: str, box: str, out: Path, fps: int, hold_last: int = 2500, colors: int = 96):
    dur = await pg.evaluate(f"ANIM.{name}.dur")
    el = await pg.query_selector(box)
    await el.scroll_into_view_if_needed()
    n = int(dur * fps) + 1
    frames = []
    for i in range(n):
        await pg.evaluate(f"ANIM.{name}.render({min(i / fps, dur)})")
        frames.append(await shot(el))
    durations = [int(1000 / fps)] * n
    durations[-1] = hold_last
    save_gif(frames, durations, out, colors)


async def interview_gif(pg, out: Path, example: str = "hidden_gap", step_ms: int = 1500):
    whys = await pg.evaluate("ANIM.iv.examples()")
    i = whys.index(example) if example in whys else 0
    await pg.evaluate(f"ANIM.iv.select({i}, 'ours'); ANIM.iv.show(0)")
    n = await pg.evaluate("ANIM.iv.count()")
    top = await pg.evaluate("document.querySelector('#ivStory').getBoundingClientRect().top + scrollY - 16")
    vh = pg.viewport_size["height"]
    frames, durations = [], []
    for k in range(1, n + 1):
        await pg.evaluate(f"ANIM.iv.show({k})")
        # newest message at the bottom of the view, but never scroll above the story box
        bottom = await pg.evaluate(f"(()=>{{const r=document.querySelectorAll('#ivChat .msg')[{k - 1}].getBoundingClientRect(); return r.bottom + scrollY;}})()")
        await pg.evaluate(f"scrollTo(0, {max(top, bottom - vh + 24)})")
        await pg.wait_for_timeout(450)                      # let the fade-in finish
        frames.append(await shot(pg))
        durations.append(step_ms if k < n else step_ms * 3)
    save_gif(frames, durations, out, colors=128)


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("page", nargs="?", default="docs/index.html")
    ap.add_argument("out_dir", nargs="?", default="docs/media")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--scheme", default="light", choices=["light", "dark"])
    ap.add_argument("--width", type=int, default=1000)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": a.width, "height": 760}, color_scheme=a.scheme, device_scale_factor=1)
        await pg.add_init_script("window.ANIM_MANUAL = true")
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        await pg.goto(Path(a.page).resolve().as_uri())
        await pg.wait_for_timeout(1000)                     # web fonts
        await canvas_gif(pg, "gate", "#gate", out / "gate.gif", a.fps, colors=32)
        await canvas_gif(pg, "learn", "#learn", out / "learn.gif", a.fps, colors=32)
        await interview_gif(pg, out / "interview.gif")
        await b.close()
    if errors:
        raise SystemExit(f"page errors: {errors}")


if __name__ == "__main__":
    asyncio.run(main())
