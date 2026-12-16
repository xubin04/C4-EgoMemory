"""Render the silent walkthrough on Windows with Pillow, PyMuPDF and OpenCV MSMF."""
from functools import cache
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
import pymupdf

from build_ppt_diagrams import q4_predictions

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs/assets"
FRAMES = ROOT / "deliverables/figures_src/keyframes"
FIG = ROOT / "deliverables/report/figures"
DATA = json.loads((ROOT / "results/groundvqa/test/analysis_summary.json").read_text("utf8"))
SIZE, FPS, END = (1920, 1080), 24, 70
INK, BLUE, TEAL, GOLD = "#101c33", "#3152bb", "#08685c", "#ffcf68"
PALE, DARK, GRAY, WHITE = "#f4f7fc", "#142542", "#475973", "#ffffff"
AUTHORS = "Shaoyan Wang · Chen Wang · Bin Xu"
CHAPTERS = {0: "Overview", 10: "Causal retrieval", 28: "C2 clarification",
            46: "4-model Pareto", 60: "Counting boundary"}


@cache
def font(size, face):
    return ImageFont.truetype(f"{face}.ttf", size)


def label(im, x, y, value, size=34, color=INK, face="segoeuib", width=None):
    f = font(size, face)
    d = ImageDraw.Draw(im)
    l, t, r, b = d.textbbox((x, y), value, font=f, anchor="lm")
    if min(l, t) < 0 or b > im.height or r > min(im.width, x + (width or im.width)):
        raise ValueError(f"Text outside bounds: {value} at {(l,t,r,b)}")
    d.text((x, y), value, fill=color, font=f, anchor="lm")


def box(im, x, y, w, h, color, radius=12):
    ImageDraw.Draw(im).rounded_rectangle((x, y, x+w-1, y+h-1), radius, fill=color)


@cache
def photo(name, w, h):
    with Image.open(FRAMES / (name + ".jpg")) as src:
        img = ImageOps.fit(src.convert("RGB"), (w, h), Image.Resampling.LANCZOS)
    if name.endswith("future"):
        img = ImageOps.colorize(img.convert("L").filter(ImageFilter.GaussianBlur(18)),
                                "#27364e", "#8d9aab")
    return img


def chart(name, w):
    with pymupdf.open(FIG / (name + ".pdf")) as doc:
        scale = 2*w / doc[0].rect.width
        p = doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale))
        return Image.frombytes("RGB", (p.width, p.height), p.samples).resize(
            (w, round(w*p.height/p.width)), Image.Resampling.LANCZOS)


def scores(key):
    rows = DATA["models"][key]["metrics"]
    return next(r for r in rows if r["method"] == "M1"), max(rows, key=lambda r: r["accuracy"])


def ease(t):
    u = min(1, max(0, t))
    return u*u*(3-2*u)


class Scene:
    """Paint once, then animate only the regions that change."""
    def __init__(self, dark=False):
        self.base = Image.new("RGB", SIZE, DARK if dark else PALE)
        self.layers = []

    def reveal(self, at, rect):
        self.layers.append((at, rect, self.base.crop(rect)))

    def frame(self, t):
        out = self.base.copy()
        for at, rect, before in reversed(self.layers):
            a = ease((t-at)/.65)
            if a < 1:
                out.paste(Image.blend(before, out.crop(rect), a) if a else before, rect)
        return out


def overview():
    scene = Scene(True)
    im = scene.base
    label(im, 96, 177, "CUHK-Shenzhen   /   NLP Track C4", 35, GOLD)
    label(im, 86, 304, "EgoMemory", 138, WHITE)
    label(im, 96, 428, "What can a wearable assistant see at query time?", 47, WHITE)
    label(im, 96, 516, AUTHORS, 36, "#d2def2", "segoeui")
    im.paste(photo("test1_145s_sauce", 560, 315), (1264, 189))
    label(im, 1264, 547, "Retrieved evidence   /   145 s", 30, GOLD)
    box(im, 96, 635, 1728, 2, "#526686")
    label(im, 96, 720, "M1   /   Uniform sampling", 37, GOLD)
    label(im, 96, 811, "64 frames", 64, WHITE)
    label(im, 96, 908, "Spread across the visible past", 34, WHITE, "segoeui")
    scene.reveal(2, (850, 660, 1840, 990))
    label(im, 884, 720, "M3-Focus   /   Causal retrieval", 37, GOLD)
    label(im, 884, 811, "Eligible(t): c.end ≤ t", 48, WHITE)
    label(im, 884, 908, "Frames: τ ≤ t", 48, WHITE)
    label(im, 1360, 811, "Completed clips", 33, "#d2def2")
    label(im, 1360, 908, "Plus the visible prefix", 33, "#d2def2")
    return scene


def retrieval():
    scene = Scene()
    im = scene.base
    label(im, 90, 154, "test_1   /   Q4   /   t = 173 s", 33, BLUE)
    label(im, 86, 243, "What did I put in the dough?", 72)
    tiles = [("082s_mixer", "82 s   Dough prep", GRAY), ("145s_sauce", "145 s   Sauce", TEAL),
             ("150s_sauce2", "150 s   Clip end", TEAL), ("172s_query", "172 s   Recent", BLUE),
             ("195s_future", "195 s   Locked", GRAY)]
    for i, (name, title, color) in enumerate(tiles):
        x = 90+i*351
        im.paste(photo("test1_"+name, 336, 189), (x, 327))
        box(im, x, 516, 336, 61, color, 0)
        label(im, x+18, 545, title, 30, WHITE, width=312)
    scene.reveal(4, (425, 305, 1490, 595))
    ImageDraw.Draw(im).rectangle((435, 321, 1133, 582), outline="#10a592", width=6)
    ImageDraw.Draw(im).rectangle((1137, 321, 1484, 582), outline=BLUE, width=6)
    scene.reveal(6, (75, 724, 1850, 1030))
    label(im, 90, 754, "Qwen3-VL-8B   /   Q4 measurements and representative crops", 31, GRAY)
    base, best = q4_predictions()
    for i, (row, title, strip, answer, color) in enumerate([
            (base, "M1 uniform", "q4_uniform", "B: sugar", "#a6393c"),
            (best, "M3-Focus", "q4_focus", "C: sauce", TEAL)]):
        x = 90 + i*885
        if i:
            scene.reveal(9, (963, 777, 1850, 1030))
        box(im, x, 781, 855, 232, WHITE)
        label(im, x+18, 815, f"{title}   /   {row['frames_used']} frames", 32, color)
        label(im, x+660, 815, answer, 36, color)
        im.paste(photo(strip, 819, 118), (x+18, 844))
        label(im, x+18, 986, f"{row['total_tokens']:,} tok    /    "
              f"{row['total_ms']/1000:.3f} s", 30, INK, "seguisb")
        if i:
            label(im, x+395, 986, f"{row['total_tokens']/base['total_tokens']-1:.1%} tokens   "
                  f"{row['total_ms']/base['total_ms']-1:.1%} latency", 28, TEAL)
    return scene


def scrub(im, t):
    pos = lambda s: 100 + round((s-82)*1720/(195-82))
    x = pos(82 + 91*ease(t/4))
    box(im, 100, 633, 1720, 9, "#c6d1e4")
    box(im, 100, 633, max(1, x-100), 9, BLUE)
    if t >= 4:
        box(im, pos(120), 626, pos(150)-pos(120), 23, TEAL)
    ImageDraw.Draw(im).ellipse((x-17, 620, x+17, 654), fill=BLUE)
    label(im, 90, 687, "Distractor", 28, GRAY)
    label(im, 643, 687, "clip_0005   /   120–150 s", 31, TEAL)
    label(im, pos(173)-112, 687, "173 s   /   Query", 30, BLUE)


def clarify():
    scene = Scene()
    im = scene.base
    label(im, 90, 151, "test_1   /   t = 88 s   /   C2 guarded clarification", 32, BLUE)
    label(im, 87, 237, "Where did I put the kneaded dough?", 68)
    for i, (name, caption) in enumerate([("long_041s", "34–48 s   /   Long piece on the board"),
                                         ("round_084s", "80–87 s   /   Round piece on the counter")]):
        x = 90 + i*885
        box(im, x, 315, 855, 592, WHITE)
        im.paste(photo("amb_dough_"+name, 488, 275), (x+183, 329))
        label(im, x+32, 646, caption, 34, GRAY, width=814)
    for at, x, y, line, color in [
            (1, 122, 722, "Ambiguous   /   “the dough”", BLUE),
            (3, 122, 792, "Which piece?", INK),
            (5, 122, 858, "“The long one.”     On the board.", TEAL),
            (1, 1007, 722, "Clear   /   “the round piece”", BLUE),
            (7, 1007, 792, "4B skips both questions; 8B asks on both.", INK),
            (9, 1007, 858, "Precision–coverage trade-off by model scale", TEAL)]:
        scene.reveal(at, (x, y-32, x+813, y+32))
        label(im, x, y, line, 36, color, width=813)
    scene.reveal(12, (80, 922, 1840, 1034))
    box(im, 90, 932, 1740, 88, DARK)
    label(im, 125, 973, "Test-28   /   Unnecessary follow-ups on clear questions:   100%  →  7.1%–14.3%", 38, WHITE)
    return scene


def pareto():
    scene = Scene()
    im = scene.base
    label(im, 90, 150, "Frozen Test-150   /   4 VLMs   /   2 families", 33, BLUE)
    label(im, 87, 230, "Accuracy rises as query cost falls", 65)
    box(im, 90, 308, 1030, 660, WHITE)
    label(im, 123, 400, "Uniform M1 vs. best memory readout", 38)
    im.paste(chart("fig1_pareto_frontier", 990), (110, 485))
    for i, key in enumerate(DATA["models"]):
        base, best = scores(key)
        y = 308 + i*171
        scene.reveal(.12 + i*.54, (1140, y, 1840, y+150))
        box(im, 1150, y, 680, 147, WHITE)
        name = key if key.startswith("Gemma") else "Qwen3-VL-"+key
        label(im, 1172, y+39, f"{name}   /   {best['method']}", 31, GRAY, width=635)
        label(im, 1172, y+99, f"{base['accuracy']:.1%} → {best['accuracy']:.1%}", 40, TEAL)
        test = {"4B": "4b_M3_Focus", "30B-A3B": "30b_M2_causal"}.get(key)
        if test:
            detail = f"p={DATA['mcnemar'][test+'_vs_M1']['p_value']:.4f}"
            if key == "30B-A3B":
                detail += f"  ·  {best['median_latency_ms']:.0f} ms"
        else:
            detail = f"{base['median_latency_ms']/best['median_latency_ms']:.1f}× faster"
        label(im, 1496, y+101, detail, 28, BLUE, width=325)
    scene.reveal(8.5, (90, 308, 1120, 968))
    box(im, 90, 308, 1030, 660, WHITE)
    threshold = DATA["breakeven"]["methods"]["M3-Focus (Causal + Rerank)"]["break_even_queries_per_hour"]
    label(im, 122, 416, "8B M3-Focus   /   Indexing breaks even at", 34, GRAY)
    label(im, 122, 484, f"{threshold} queries per video hour", 46, BLUE)
    im.paste(chart("fig3_breakeven_cost", 972), (119, 558))
    return scene


def counting():
    scene = Scene()
    im = scene.base
    label(im, 90, 157, "test_4   /   Q27   /   Counting boundary", 34, BLUE)
    label(im, 86, 246, "How many wires did I pick up?", 70)
    for i, name in enumerate(["125s_cables", "128s_wire1", "129s_wire2"]):
        x = 90+i*588
        if i:
            scene.reveal((i-1)*.55, (x, 320, x+564, 750))
        im.paste(photo("count_test4_"+name, 564, 423), (x, 320))
        box(im, x+16, 337, 116, 54, DARK)
        label(im, x+31, 362, name[:3]+" s", 31, WHITE)
    label(im, 90, 813, "3 pickups in 3 seconds. The 8B model counted two.", 49)
    scene.reveal(2, (80, 870, 1840, 1010))
    label(im, 90, 931, "Counting (n=15)   /   100% evidence coverage   /   33.3%–53.3% accuracy", 40, TEAL)
    return scene


def closing():
    scene = Scene(True)
    im = scene.base
    label(im, 100, 252, "EgoMemory", 120, WHITE)
    label(im, 108, 394, AUTHORS, 44, GOLD)
    label(im, 108, 536, "Interactive Workbench", 63, WHITE)
    label(im, 108, 639, "A2 Poster   /   Final Report", 55, WHITE)
    label(im, 108, 836, "xubin04.github.io/C4-EgoMemory/", 50, GOLD)
    with Image.open(ROOT / "deliverables/poster/figures/qr_demo.png") as qr:
        im.paste(qr.resize((480, 480), Image.Resampling.NEAREST), (1310, 330))
    return scene


def chrome(im, t):
    box(im, 0, 0, 1920, 96, INK, 0)
    current = max(at for at in CHAPTERS if at <= t)
    for x, (at, name) in zip([86, 315, 650, 1003, 1332], CHAPTERS.items()):
        label(im, x, 46, name, 29, GOLD if current == at else "#c0cde1")
        if current == at:
            box(im, x, 82, round(font(29, "segoeuib").getlength(name)), 5, GOLD)
    box(im, 1699, 18, 145, 59, "#304464", 29)
    label(im, 1726, 46, f"{int(t)//60:02}:{int(t)%60:02}", 32, WHITE, "consolab")
    box(im, 0, 1064, 1920, 16, "#c5d1e3", 0)
    box(im, 0, 1064, round(1920*(t+1/FPS)/END), 16, GOLD, 0)


def main():
    scenes = {0: overview(), 10: retrieval(), 28: clarify(), 46: pareto(),
              60: counting(), 66: closing()}
    ASSETS.mkdir(exist_ok=True)
    scenes[0].base.save(ASSETS / "egomemory_demo_poster.jpg", quality=96, subsampling=0)
    # Finish each transition before the seek target, without blending two sets of text.
    first_frames = {start: scene.frame(0) for start, scene in scenes.items()}
    scrub(first_frames[10], 0)
    dest = ASSETS / "egomemory_demo.mp4"
    with TemporaryDirectory(dir=ASSETS) as temp:
        raw = Path(temp) / "walkthrough.mp4"
        writer = cv2.VideoWriter(str(raw), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), FPS, SIZE)
        if not writer.isOpened():
            raise RuntimeError("Windows Media Foundation H.264 encoder unavailable")
        try:
            for n in range(END*FPS):
                t = n/FPS
                start = max(at for at in scenes if at <= t)
                local = t-start
                im = scenes[start].frame(local)
                if start == 10:
                    scrub(im, local)
                upcoming = int(t)+1
                if upcoming in first_frames and upcoming-t < .5:
                    edge = round(SIZE[0]*ease(2*(upcoming-t)))
                    region = (edge, 96, SIZE[0], 1064)
                    im.paste(first_frames[upcoming].crop(region), region)
                    box(im, edge, 96, 6, 968, GOLD, 0)
                chrome(im, t)
                writer.write(cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        if raw.stat().st_size >= 12_000_000:
            # Some MSMF drivers use a fixed high bitrate even for still scenes.
            import imageio_ffmpeg
            import subprocess
            small = Path(temp) / "web.mp4"
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", str(raw),
                            "-an", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(small)], check=True)
            raw = small
        cap = cv2.VideoCapture(str(raw))
        try:
            if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != END*FPS or raw.stat().st_size >= 12_000_000:
                raise RuntimeError("Walkthrough failed duration or size check")
        finally:
            cap.release()
        raw.replace(dest)
    print(dest, dest.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
