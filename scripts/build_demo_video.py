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
POSTER_FIG = ROOT / "deliverables/poster/figures"
DATA = json.loads((ROOT / "results/groundvqa/test/analysis_summary.json").read_text("utf8"))
SIZE, FPS, END = (1920, 1080), 24, 70
INK, PLUM, TEAL, MINT = "#1e1630", "#5b2d82", "#0f766e", "#6fe3ce"
PALE, DARK, GRAY, WHITE = "#f7f5fa", "#241138", "#58506b", "#ffffff"
BRICK, LAVENDER = "#b43e3e", "#ddd3ec"
AUTHORS = "Shaoyan Wang · Chen Wang · Bin Xu"
CHAPTERS = {0: "Overview", 10: "Causal retrieval", 28: "Selective clarification",
            46: "4-model results", 60: "Counting limit"}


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
                                "#342447", "#9b8eb0")
    return img


def poster_chart(name, w):
    with pymupdf.open(POSTER_FIG / (name + ".pdf")) as doc:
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
    label(im, 96, 177, "CUHK-Shenzhen   /   NLP Track C4   /   Group 136", 34, MINT)
    label(im, 86, 304, "EgoMemory", 136, WHITE)
    label(im, 96, 428, "Causal video memory and selective clarification", 46, WHITE)
    label(im, 96, 516, AUTHORS, 35, LAVENDER, "segoeui")
    im.paste(photo("test1_145s_sauce", 560, 315), (1264, 189))
    label(im, 1264, 547, "Retrieved evidence   /   145 s", 30, MINT)
    box(im, 96, 635, 1728, 2, "#61487c")
    label(im, 96, 720, "M1   /   Uniform sampling", 37, MINT)
    label(im, 96, 811, "64 frames", 64, WHITE)
    label(im, 96, 908, "Spread across the visible past", 34, WHITE, "segoeui")
    scene.reveal(2, (850, 660, 1840, 990))
    label(im, 884, 720, "M3-Focus   /   Causal retrieval", 37, MINT)
    label(im, 884, 811, "Eligible(t): c.end ≤ t", 48, WHITE)
    label(im, 884, 908, "Frames: τ ≤ t", 48, WHITE)
    label(im, 1360, 811, "Only past clips", 33, LAVENDER)
    label(im, 1360, 908, "Plus recent frames", 33, LAVENDER)
    return scene


def retrieval():
    scene = Scene()
    im = scene.base
    label(im, 90, 154, "test_1   /   Q4   /   t = 173 s", 33, PLUM)
    label(im, 86, 243, "What did I put in the dough?", 72)
    tiles = [("082s_mixer", "82 s   Dough prep", GRAY), ("145s_sauce", "145 s   Sauce", TEAL),
             ("150s_sauce2", "150 s   Clip end", TEAL), ("172s_query", "172 s   Recent", PLUM),
             ("195s_future", "195 s   Locked", GRAY)]
    for i, (name, title, color) in enumerate(tiles):
        x = 90+i*351
        im.paste(photo("test1_"+name, 336, 189), (x, 327))
        box(im, x, 516, 336, 61, color, 0)
        label(im, x+18, 545, title, 30, WHITE, width=312)
    scene.reveal(4, (425, 305, 1490, 595))
    ImageDraw.Draw(im).rectangle((435, 321, 1133, 582), outline=TEAL, width=6)
    ImageDraw.Draw(im).rectangle((1137, 321, 1484, 582), outline=PLUM, width=6)
    scene.reveal(6, (75, 724, 1850, 1030))
    label(im, 90, 754, "Qwen3-VL-8B   /   Q4 comparison and sampled frames", 31, GRAY)
    base, best = q4_predictions()
    for i, (row, title, strip, answer, color) in enumerate([
            (base, "M1 uniform", "q4_uniform", "B: sugar", BRICK),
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
    box(im, 100, 633, 1720, 9, "#d5cde3")
    box(im, 100, 633, max(1, x-100), 9, PLUM)
    if t >= 4:
        box(im, pos(120), 626, pos(150)-pos(120), 23, TEAL)
    ImageDraw.Draw(im).ellipse((x-17, 620, x+17, 654), fill=PLUM)
    label(im, 90, 687, "Distractor", 28, GRAY)
    label(im, 643, 687, "clip_0005   /   120–150 s", 31, TEAL)
    label(im, pos(173)-112, 687, "173 s   /   Query", 30, PLUM)


def clarify():
    scene = Scene()
    im = scene.base
    label(im, 90, 151, "test_1   /   t = 88 s   /   C2 selective clarification", 32, PLUM)
    label(im, 87, 237, "Where did I put the kneaded dough?", 68)
    for i, (name, caption) in enumerate([("long_041s", "34–48 s   /   Long piece on the board"),
                                         ("round_084s", "80–87 s   /   Round piece on the counter")]):
        x = 90 + i*885
        box(im, x, 315, 855, 592, WHITE)
        im.paste(photo("amb_dough_"+name, 488, 275), (x+183, 329))
        label(im, x+32, 646, caption, 34, GRAY, width=814)
    for at, x, y, line, color in [
            (1, 122, 722, "Ambiguous   /   “the dough”", PLUM),
            (3, 122, 792, "Which piece?", INK),
            (5, 122, 858, "“The long one.”     On the board.", TEAL),
            (1, 1007, 722, "Clear   /   “the round piece”", PLUM),
            (7, 1007, 792, "4B skips both questions; 8B asks on both.", INK),
            (9, 1007, 858, "Scale trade-off: coverage vs. extra asks", TEAL)]:
        scene.reveal(at, (x, y-32, x+813, y+32))
        label(im, x, y, line, 36, color, width=813)
    scene.reveal(12, (80, 922, 1840, 1034))
    box(im, 90, 932, 1740, 88, DARK)
    label(im, 125, 973, "Test-28   /   Extra asks on clear questions:   100%  →  7.1%–14.3%", 38, WHITE)
    return scene


def pareto():
    scene = Scene()
    im = scene.base
    label(im, 90, 150, "Test-150   /   4 VLMs   /   2 model families", 33, PLUM)
    label(im, 87, 230, "Higher accuracy at lower query cost", 65)
    box(im, 90, 308, 1030, 660, WHITE)
    label(im, 123, 388, "64-frame M1 vs. best memory method", 36)
    ch = poster_chart("poster_pareto", 970)
    im.paste(ch, (120, 485))
    label(im, 123, 845, "4B, 8B, and Gemma-3-12B peak with M3-Focus; 30B-A3B peaks with M2-causal.", 24, GRAY, "segoeui", width=960)
    for i, key in enumerate(DATA["models"]):
        base, best = scores(key)
        y = 308 + i*171
        scene.reveal(.12 + i*.54, (1140, y, 1840, y+150))
        box(im, 1150, y, 680, 147, WHITE)
        name = key if key.startswith("Gemma") else ("Qwen3-VL-30B-A3B (3B active)" if key == "30B-A3B" else "Qwen3-VL-"+key)
        label(im, 1172, y+39, f"{name}   /   {best['method']}", 26 if len(name) > 18 else 31, GRAY, width=635)
        label(im, 1172, y+99, f"{base['accuracy']:.1%} → {best['accuracy']:.1%}", 40, TEAL)
        test = {"4B": "4b_M3_Focus", "30B-A3B": "30b_M2_causal"}.get(key)
        if test:
            detail = f"p={DATA['mcnemar'][test+'_vs_M1']['p_value']:.4f}"
            if key == "30B-A3B":
                detail += f"  ·  {best['median_latency_ms']:.0f} ms"
        else:
            detail = f"{base['median_latency_ms']/best['median_latency_ms']:.1f}× faster"
        label(im, 1496, y+101, detail, 27, PLUM, width=325)
    scene.reveal(8.5, (90, 308, 1120, 968))
    box(im, 90, 308, 1030, 660, WHITE)
    be_m2 = DATA["breakeven"]["methods"]["M2-causal (Active + Top-3)"]
    be_m3 = DATA["breakeven"]["methods"]["M3-Focus (Causal + Rerank)"]
    m1_8b = scores("8B")[0]
    m1_tok = DATA["breakeven"].get("m1_query_tokens", m1_8b["avg_query_tokens"])
    idx_mb = DATA["breakeven"].get("index_size_mb", 1.24)
    idx_tok_h = DATA["breakeven"].get("index_tokens_per_hour", 647948)
    label(im, 126, 378, "Indexing cost breaks even as queries add up", 33, GRAY)
    label(im, 126, 444, f"Index pays off above {be_m3['break_even_queries_per_hour']} queries / video hour", 38, PLUM)
    box(im, 126, 510, 465, 130, PALE, 12)
    label(im, 150, 548, "Upfront index (398 clips)", 24, GRAY)
    label(im, 150, 598, f"{idx_mb:.2f} MB  ·  {idx_tok_h/1000:.0f}k tok/h", 30, PLUM)
    box(im, 616, 510, 465, 130, PALE, 12)
    label(im, 640, 548, "M1 baseline (64 frames)", 24, GRAY)
    label(im, 640, 598, f"{m1_tok:,.0f} tok / query", 30, INK)
    label(im, 126, 692, f"M2-causal ({be_m2['query_tokens']:,.0f} tok/q)", 28, PLUM)
    label(im, 725, 692, f"{be_m2['break_even_queries_per_hour']} q / video-hour", 30, PLUM)
    box(im, 126, 724, 955, 24, "#ebe4f5", 8)
    box(im, 126, 724, round(955 * (be_m2["break_even_queries_per_hour"] / 120.0)), 24, PLUM, 8)
    label(im, 126, 804, f"M3-Focus ({be_m3['query_tokens']:,.0f} tok/q)", 28, TEAL)
    label(im, 725, 804, f"{be_m3['break_even_queries_per_hour']} q / video-hour", 30, TEAL)
    box(im, 126, 836, 955, 24, "#dff0ed", 8)
    box(im, 126, 836, round(955 * (be_m3["break_even_queries_per_hour"] / 120.0)), 24, TEAL, 8)
    label(im, 126, 908, f"About {be_m2['break_even_queries_per_8min_video']:.1f} to {be_m3['break_even_queries_per_8min_video']:.1f} queries per 8-min clip offset indexing cost.", 24, GRAY, "segoeui", width=955)
    return scene


def counting():
    scene = Scene()
    im = scene.base
    label(im, 90, 157, "test_4   /   Q27   /   Honest limit: fast counting", 34, PLUM)
    label(im, 86, 246, "How many wires did I pick up?", 70)
    for i, name in enumerate(["125s_cables", "128s_wire1", "129s_wire2"]):
        x = 90+i*588
        if i:
            scene.reveal((i-1)*.55, (x, 320, x+564, 750))
        im.paste(photo("count_test4_"+name, 564, 423), (x, 320))
        box(im, x+16, 337, 116, 54, DARK)
        label(im, x+31, 362, name[:3]+" s", 31, WHITE)
    label(im, 90, 813, "3 wire pickups in 3 seconds. 8B counted two.", 49)
    scene.reveal(2, (80, 870, 1840, 1010))
    label(im, 90, 931, "Counting (n=15)   /   100% evidence hit   /   33.3%–53.3% accuracy", 40, TEAL)
    return scene


def closing():
    scene = Scene(True)
    im = scene.base
    label(im, 100, 252, "EgoMemory", 120, WHITE)
    label(im, 108, 394, f"{AUTHORS}   ·   Group 136", 40, MINT)
    label(im, 108, 536, "Live Demo Workbench", 62, WHITE)
    label(im, 108, 639, "A2 Poster   /   Final Report", 52, LAVENDER)
    label(im, 108, 836, "xubin04.github.io/C4-EgoMemory/", 48, MINT)
    box(im, 1286, 306, 528, 528, WHITE, 24)
    with Image.open(POSTER_FIG / "qr_demo.png") as qr:
        im.paste(qr.resize((480, 480), Image.Resampling.NEAREST), (1310, 330))
    return scene


def chrome(im, t):
    box(im, 0, 0, 1920, 96, INK, 0)
    current = max(at for at in CHAPTERS if at <= t)
    for x, (at, name) in zip([86, 285, 567, 928, 1213], CHAPTERS.items()):
        label(im, x, 46, name, 29, MINT if current == at else "#c7bedb")
        if current == at:
            box(im, x, 82, round(font(29, "segoeuib").getlength(name)), 5, MINT)
    box(im, 1699, 18, 145, 59, "#3b2457", 29)
    label(im, 1726, 46, f"{int(t)//60:02}:{int(t)%60:02}", 32, WHITE, "consolab")
    box(im, 0, 1064, 1920, 16, "#ddd5ea", 0)
    box(im, 0, 1064, round(1920*(t+1/FPS)/END), 16, TEAL, 0)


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
                    box(im, edge, 96, 6, 968, MINT, 0)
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
