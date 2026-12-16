"""Build editable 16:9 evidence plates with python-pptx; export with Windows PowerPoint and pypdf."""
from io import BytesIO
from math import floor
import os
from pathlib import Path
import subprocess
import tempfile

from PIL import Image, ImageOps
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "deliverables/figures_src"
RES = ROOT / "results/groundvqa/test"
AUTHORS = "Shaoyan Wang, Chen Wang, Bin Xu"
INK, NAVY, TEAL, GOLD, PLUM, RED = "1D283A", "3C5488", "2E8B7F", "B8862D", "6B3FA0", "B85A52"
GRAY, LIGHT, WHITE, GREEN, BROWN = "48586E", "D8E0EA", "FFFFFF", "14685F", "865A11"
CRIMSON = "99453E"
rgb = RGBColor.from_string


def export_pdf(pptx, pdf):
    script = """
    $ErrorActionPreference = 'Stop'
    $app = New-Object -ComObject PowerPoint.Application
    try {
        $deck = $app.Presentations.Open($env:C4_PPT, -1, 0, 0)
        try { $deck.SaveAs($env:C4_PDF, 32) } finally { $deck.Close() }
    } finally { [void][Runtime.InteropServices.Marshal]::ReleaseComObject($app) }
    """
    subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                   env=dict(os.environ, C4_PPT=str(pptx), C4_PDF=str(pdf)), check=True, timeout=90)


def presentation(w, h):
    p = Presentation()
    p.slide_width, p.slide_height = Pt(w), Pt(h)
    p._element.sldSz.set("type", "screen16x9" if w * 9 == h * 16 else "custom")
    p.core_properties.author = AUTHORS
    p.core_properties.last_modified_by = AUTHORS
    p.core_properties.title = "EgoMemory"
    return p


class Canvas:
    """All dimensions are in points. Midline anchors keep type aligned horizontally."""

    def __init__(self, p):
        self.slide = p.slides.add_slide(p.slide_layouts[6])
        self.s = self.slide.shapes

    def box(self, x, y, w, h, fill=None, edge=None, lw=1, kind=MSO_SHAPE.RECTANGLE):
        a = self.s.add_shape(kind, Pt(x), Pt(y), Pt(w), Pt(h))
        a.shadow.inherit = False
        if fill:
            a.fill.solid()
            a.fill.fore_color.rgb = rgb(fill)
        else:
            a.fill.background()
        if edge:
            a.line.color.rgb = rgb(edge)
            a.line.width = Pt(lw)
        else:
            a.line.fill.background()
        return a

    def rounded_box(self, x, y, w, h, fill=None, edge=LIGHT, lw=0.8, radius=6.0):
        a = self.box(x, y, w, h, fill=fill, edge=edge, lw=lw, kind=MSO_SHAPE.ROUNDED_RECTANGLE)
        a.adjustments[0] = min(0.15, radius / min(w, h))
        return a

    def label(self, x, y, w, content, size=16, color=INK, bold=False, align="left", font="Arial"):
        t = self.s.add_textbox(Pt(x), Pt(y - size * .64), Pt(w), Pt(size * 1.28))
        t.name = content
        f = t.text_frame
        f.margin_top = f.margin_bottom = f.margin_left = f.margin_right = 0
        f.auto_size = MSO_AUTO_SIZE.NONE
        f.word_wrap = False
        f.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = f.paragraphs[0]
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        p.text = content
        p.font.name, p.font.size, p.font.bold = font, Pt(size), bold
        p.font.color.rgb = rgb(color)
        return t

    def line(self, x, y, x2, y2, color=LIGHT, width=1.5, arrow=False, dashed=False):
        c = self.s.add_connector(MSO_CONNECTOR.STRAIGHT, Pt(x), Pt(y), Pt(x2), Pt(y2))
        c.shadow.inherit = False
        c.line.width = Pt(width)
        c.line.color.rgb = rgb(color)
        if dashed:
            c.line.dash_style = MSO_LINE_DASH_STYLE.DASH
        if arrow:
            tip = OxmlElement("a:tailEnd")
            tip.set("type", "triangle")
            c.line._get_or_add_ln().append(tip)
        return c

    def photo(self, suffix, x, y, w, h, edge=None, future=False, border_pt=2.0):
        path = next((SRC / "keyframes").glob("*" + suffix + ".jpg"))
        im = Image.open(path)
        stream = BytesIO()
        if future:
            im = ImageOps.colorize(im.convert("L"), "#8C97A6", "#EDF1F6")
            im.save(stream, format="PNG")
            stream.seek(0)
        a = self.s.add_picture(stream if future else str(path), Pt(x), Pt(y), Pt(w), Pt(h))
        a.name = path.stem
        ratio = im.width * h / (im.height * w)
        if ratio > 1:
            a.crop_left = a.crop_right = (1 - 1 / ratio) / 2
        else:
            a.crop_top = a.crop_bottom = (1 - ratio) / 2
        if edge:
            a.line.color.rgb, a.line.width = rgb(edge), Pt(border_pt)
        return a


def _uniform(a, b, n):
    return [floor((a + (b - a) * i / (n - 1)) * 1000) / 1000 for i in range(n)]


def method(d):
    t, b, rb, line = d.label, d.box, d.rounded_box, d.line

    # 5 cohesive rounded cards (no shadows, 10 pt gutters)
    rb(8, 6, 944, 180, WHITE, LIGHT, 0.8)        # A. Causal video stream
    rb(8, 196, 354, 180, "F7F9FC", LIGHT, 0.8)   # B. Hybrid retrieval
    rb(372, 196, 580, 180, "F7F9FC", LIGHT, 0.8) # C. M3-Focus proportional sampling
    rb(8, 386, 354, 148, "F8F5FC", LIGHT, 0.8)   # D. C2 clarification example
    rb(372, 386, 580, 148, "F3F9F7", LIGHT, 0.8) # E. Real Q4 VLM comparison

    # Card A: Real video frames & strict causal wall (t = 173 s)
    t(20, 24, 240, "test_1.mp4 · Q4", 17, NAVY, True)
    t(264, 24, 444, "What did I put in the dough?", 20, INK, True, "center")
    t(714, 24, 226, "Causal cutoff: 173 s", 17, RED, True, "right")

    frames = [
        (20, "082s_mixer", None, False, "82 s · Dough prep", "60–90 s", GRAY),
        (250, "145s_sauce", GOLD, False, "145 s · Tomato sauce", "120–150 s", BROWN),
        (480, "172s_query", TEAL, False, "172 s · Active clip", "Frames only", GREEN),
        (722, "195s_future", LIGHT, True, "195 s · Future", "Not accessible", GRAY),
    ]
    for x, key, edge, is_future, cap1, cap2, c1 in frames:
        d.photo(key, x, 43, 218, 103, edge, is_future, border_pt=1.0 if is_future else 2.0)
        t(x, 157, 218, cap1, 15, c1, True, "center")
        t(x, 175, 218, cap2, 13, GRAY, False, "center")

    line(710, 40, 710, 178, RED, 1.8, dashed=True)
    rb(776, 80, 110, 29, WHITE, LIGHT, 0.8, 4.0)
    t(776, 94.5, 110, "c.end > t", 16, INK, True, "center")

    # Card B: Hybrid retrieval (real ordered Top-3 clips, zero fake bars)
    t(20, 214, 330, "Hybrid retrieval", 19, NAVY, True)
    t(20, 239, 330, "BM25 + Qwen3-Emb", 16, INK)
    t(20, 261, 330, "RRF → listwise reranking", 16, NAVY, True)
    line(20, 276, 350, 276, LIGHT, 0.8)
    rb(16, 307, 338, 29, "FCF1D8", "E8CFA0", 0.6, 4.0)

    retrieved = [
        (292, "1", "clip_0003", "60–90 s", "Dough prep", GRAY, False),
        (321, "2", "clip_0005", "120–150 s", "Add sauce", BROWN, True),
        (350, "3", "clip_0004", "90–120 s", "Scraper", GRAY, False),
    ]
    for cy, rank, cid, span, desc, col, is_bold in retrieved:
        t(20, cy, 24, rank, 15, col, is_bold, "center")
        t(46, cy, 90, cid, 15, col, is_bold)
        t(140, cy, 96, span, 15, col, is_bold)
        t(240, cy, 110, desc, 15, col, is_bold)

    # Card C: Proportional 0-173 s frame sampling timeline (derived from select_m3_focus)
    t(384, 214, 342, "M3-Focus · 25 unique frames", 19, NAVY, True)
    t(728, 214, 212, "Test-150: mean <25, max 27", 14, GRAY, False, "right")

    x_scale = lambda s: 500.0 + 424.0 * s / 173.0
    global_ts = _uniform(0, 173, 6)
    clip_ts = [ts for a, b in ((60, 90), (120, 150), (90, 120)) for ts in _uniform(a, b, 5)]
    tail_ts = _uniform(138, 173, 7)
    m1_ts = _uniform(0, 173, 64)
    assert len(set(global_ts + clip_ts + tail_ts)) == 25

    # Evidence window 120-150 s background highlight behind ticks
    ev_x0, ev_x1 = x_scale(120), x_scale(150)
    b(ev_x0, 258, ev_x1 - ev_x0, 70, "FCF1D8")

    # Axis and labels at real proportional timestamps
    line(500, 253, 924, 253, GRAY, 1.0)
    for sec, txt in [(0, "0"), (30, "30"), (60, "60"), (90, "90"), (120, "120"), (150, "150"), (173, "173 s")]:
        tx = x_scale(sec)
        line(tx, 250, tx, 256, GRAY, 0.9)
        w_lbl = 40 if sec == 173 else 32
        t(tx - w_lbl / 2, 239, w_lbl, txt, 13, INK if sec == 173 else GRAY, sec == 173, "center")

    tracks = [
        (271, "Global · 6", global_ts, NAVY, 2.0),
        (295, "Top 3 · 15", clip_ts, GOLD, 2.0),
        (319, "Last 35 s · 7", tail_ts, TEAL, 2.0),
        (351, "M1 · 64", m1_ts, GRAY, 1.15),
    ]
    for cy, lbl, stamps, col, tick_w in tracks:
        if cy == 351:
            line(384, 334, 940, 334, LIGHT, 0.8)
        t(384, cy, 110, lbl, 15, GREEN if lbl.startswith("Last") else (BROWN if lbl.startswith("Top") else col), True)
        line(500, cy, 924, cy, "E1E7F0", 0.7)
        seen_shared = set()
        for ts in stamps:
            is_shared_edge = lbl.startswith("Top") and ts in (90.0, 120.0)
            if is_shared_edge:
                if ts in seen_shared:
                    continue
                seen_shared.add(ts)
                b(x_scale(ts) - 1.5, cy - 7, 3.0, 14, BROWN)
            else:
                b(x_scale(ts) - tick_w / 2, cy - 6, tick_w, 12, col)

    # Card D: C2 Guarded clarification with real dough ambiguity keyframes
    t(20, 403, 330, "C2 · Guarded clarification", 18, PLUM, True)
    t(20, 425, 330, "Separate test · 88 s", 14, GRAY)
    d.photo("long_041s", 20, 440, 80, 51, PLUM, border_pt=1.5)
    d.photo("round_084s", 108, 440, 80, 51, TEAL, border_pt=1.5)
    t(20, 503, 80, "Long", 14, PLUM, True, "center")
    t(108, 503, 80, "Round", 14, GREEN, True, "center")
    t(200, 450, 150, "Which piece?", 17, PLUM, True)
    t(200, 473, 150, "Long or round?", 15, INK)
    t(200, 496, 150, "Clear reference:", 14, GRAY)
    t(200, 517, 150, "Answer directly", 15, NAVY, True)

    # Card E: Real Qwen3-VL-8B Q4 cost & answer comparison
    t(384, 404, 556, "Qwen3-VL-8B · Q4 readout", 19, NAVY, True)
    cols = [(384, 122, "left"), (508, 66, "right"), (578, 86, "right"), (670, 102, "right"), (796, 144, "left")]
    headers = ["Method", "Frames", "Tokens", "Latency", "Answer"]
    for (cx, cw, al), hdr in zip(cols, headers):
        t(cx, 432, cw, hdr, 15, GRAY, True, al)
    line(384, 444, 940, 444, LIGHT, 0.8)
    rb(380, 447, 564, 28, "E4F2EE", "B8DDD4", 0.6, 4.0)

    row_focus = ["M3-Focus", "25", "5,054", "6.052 s", "C: sauce"]
    row_m1 = ["M1 uniform", "64", "10,194", "13.087 s", "B: sugar"]
    for (cx, cw, al), val in zip(cols, row_focus):
        t(cx, 461, cw, val, 17, GREEN, True, al)
    for j, ((cx, cw, al), val) in enumerate(zip(cols, row_m1)):
        t(cx, 490, cw, val, 17, CRIMSON if j == 4 else INK, j == 4, al)
    t(384, 518, 556, "50.4% fewer tokens · 53.8% lower latency", 15, GREEN, True)


def cases(d):
    t, line = d.label, d.line
    for i, (title, context, color) in enumerate([
        ("(a)  Focused memory", "test_1  ·  Q4  ·  173 s", NAVY),
        ("(b)  Guarded clarification", "test_1  ·  Dough pair  ·  88 s", PLUM),
        ("(c)  Discrete counting", "test_4  ·  Q27  ·  127–130 s", CRIMSON),
    ]):
        y = 5 + 180 * i
        t(10, y + 17, 266, title, 20, color, True)
        t(10, y + 47, 266, context, 16, GRAY)
        if i:
            line(10, y - 5, 949, y - 5)

    for y, first, second in [
        (97, "What did I put", "in the dough?"),
        (277, "Where did I put the", "kneaded dough?"),
        (457, "How many wires did I", "pick from the floor?"),
    ]:
        t(10, y, 266, first, 20, INK, True)
        t(10, y + 26, 266, second, 20, INK, True)

    for y, left, right, a, b_lbl, ca, cb in [
        (14, "082s_mixer", "150s_sauce2", "60–90 s · Distractor", "142–156 s · Evidence", GRAY, GOLD),
        (194, "long_041s", "round_084s", "34–48 s · Board", "80–87 s · Table", PLUM, TEAL),
    ]:
        d.photo(left, 280, y, 200, 120, ca, border_pt=1.5)
        d.photo(right, 488, y, 200, 120, cb, border_pt=1.5)
        t(280, y + 144, 200, a, 16, GRAY, True, "center")
        t(488, y + 144, 200, b_lbl, 16, BROWN if cb == GOLD else GREEN, True, "center")

    # Right column (x=704, w=244): aligned outcomes without floating glyphs
    t(704, 26, 244, "8B uniform sampling", 16, GRAY, True)
    t(704, 56, 244, "M1: B · sugar", 21, CRIMSON, True)
    t(704, 104, 244, "Retrieved clip_0005", 16, BROWN, True)
    t(704, 134, 244, "M3-Focus: C · sauce", 21, GREEN, True)

    t(704, 207, 244, "Long or round?", 19, PLUM, True)
    t(704, 234, 244, "8B asks which piece.", 17)
    t(704, 275, 244, "Clear: “round piece”", 18, NAVY, True)
    t(704, 303, 244, "4B: skips both cases", 17, GRAY, True)
    t(704, 331, 244, "8B: asks on both", 17)

    for i, (key, label) in enumerate([("125s_cables", "125 s"), ("128s_wire1", "127.8 s"), ("129s_wire2", "129.4 s")]):
        x = 280 + i * 138
        d.photo(key, x, 380, 132, 112, border_pt=1.5)
        t(x, 514, 132, label, 16, GRAY, True, "center")

    t(704, 387, 244, "Predicted: 2 / Gold: 3", 20, CRIMSON, True)
    t(704, 424, 244, "M3-Focus · n = 15", 17, NAVY, True)
    t(704, 456, 244, "100% evidence coverage", 17, INK)
    t(704, 486, 244, "33.3–53.3% accuracy", 17, INK, True)


def main():
    deck = presentation(960, 540)
    method(Canvas(deck))
    cases(Canvas(deck))
    dest = SRC / "egomemory_diagrams.pptx"
    deck.save(dest)
    out = RES / "figures"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "slides.pdf"
        export_pdf(dest, pdf)
        slides = PdfReader(pdf)
        for page, name in zip(slides.pages, ("fig_method_overview", "fig_qualitative_cases"), strict=True):
            writer = PdfWriter()
            # Both plates are opaque. PowerPoint's redundant transparency groups
            # conflict when pdfTeX places the two PDFs on the same poster page.
            page.pop("/Group", None)
            writer.add_page(page)
            writer.add_metadata({"/Author": AUTHORS})
            writer.write(out / (name + ".pdf"))


if __name__ == "__main__":
    main()
