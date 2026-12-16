"""Build editable 16:9 evidence plates with python-pptx; export with Windows PowerPoint and pypdf."""
from io import BytesIO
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
GRAY, LIGHT, WHITE, GREEN, BROWN = "48586E", "CFD8E4", "FFFFFF", "14685F", "865A11"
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
    """All dimensions are in points. Midline anchors keep type aligned with the filmstrip."""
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

    def photo(self, suffix, x, y, w, h, edge=None, future=False):
        path = next((SRC / "keyframes").glob("*" + suffix + ".jpg"))
        im = Image.open(path)
        stream = BytesIO()
        if future:
            im = ImageOps.colorize(im.convert("L"), "#74808F", "#F3F5F8")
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
            a.line.color.rgb, a.line.width = rgb(edge), Pt(3)


def method(d):
    t, b, line = d.label, d.box, d.line
    t(10, 16, 370, "Causal video stream    /    test_1.mp4", 19, NAVY, True)
    t(386, 16, 320, "What did I put in the dough?", 19, INK, True)
    t(706, 16, 245, "Causal wall   t = 173 s", 18, RED, True, "right")
    for x, key, time, action, c in [
        (10, "082s_mixer", "60–90 s", "Dough prep", GRAY),
        (248, "145s_sauce", "120–150 s", "Tomato sauce", GOLD),
        (486, "172s_query", "150–173 s", "Active clip", TEAL),
        (734, "195s_future", "195 s", "Blocked future", GRAY),
    ]:
        d.photo(key, x, 37, 216, 111, c if c in (TEAL, GOLD) else None, x == 734)
        t(x, 167, 216, time, 16, GRAY)
        t(x, 167, 216, action, 16, {TEAL: GREEN, GOLD: BROWN}.get(c, c), True, "right")
    line(10, 186, 947, 186, GRAY, 1.5, True)
    for x, c in [(118, GRAY), (356, GOLD), (594, TEAL), (842, GRAY)]:
        b(x - 4, 182, 8, 8, c, kind=MSO_SHAPE.OVAL)
    line(718, 31, 718, 198, RED, 2.5, dashed=True)
    b(738, 113, 106, 31, WHITE)
    t(738, 129, 106, "c.end > t", 17, INK, True, "center")
    line(356, 191, 356, 202, GOLD, 2)
    line(356, 202, 149, 202, GOLD, 2)
    line(149, 202, 149, 216, GOLD, 2, True)
    line(594, 191, 594, 202, TEAL, 2)
    line(594, 202, 805, 202, TEAL, 2)
    line(805, 202, 805, 216, TEAL, 2, True)
    b(10, 220, 276, 138, "FCF6E8")
    b(10, 220, 4, 138, GOLD)
    t(23, 237, 260, "30 s episodic index", 19, BROWN, True)
    t(23, 264, 260, "clip_0005    120–150 s", 17, INK, True)
    t(23, 291, 260, "Caption: cook adds sauce", 16)
    t(23, 316, 260, "Objects: trays, dough", 16)
    t(23, 341, 260, "State: plain → sauced", 16)
    line(292, 289, 322, 289, NAVY, 2.5, True)
    t(332, 237, 254, "Hybrid retrieval", 19, NAVY, True)
    t(332, 264, 265, "BM25 + Qwen3-Emb", 17)
    t(332, 291, 265, "RRF → listwise rerank", 17, NAVY, True)
    # Show returned IDs, not invented retrieval scores. Bar length encodes list order.
    for i, suffix in enumerate(("0003", "0005", "0004")):
        y = 314 + 19 * i
        t(332, y, 110, "clip_" + suffix, 15, BROWN if i == 1 else GRAY, i == 1)
        b(445, y - 4, 120 - 28 * i, 8, GOLD if i == 1 else "9EAFCE")
    line(583, 289, 616, 289, NAVY, 2.5, True)
    t(628, 237, 322, "M3-Focus frame selection", 19, NAVY, True)
    for i, (name, n, color) in enumerate([("Global context", 6, NAVY), ("Top 3 clips", 15, GOLD),
                                            ("Last 35 s", 7, TEAL)]):
        y = 264 + i * 25
        t(628, y, 147, name, 16)
        for j in range(n):
            b(772 + j * 11 + (j // 5 * 5 if i == 1 else 0), y - 7, 8, 14, color)
    t(628, 344, 322, "Mean < 25 frames   /   Max 27", 17, GREEN, True)
    line(10, 374, 950, 374)
    line(816, 355, 816, 389, TEAL, 2.5, True)
    t(10, 397, 515, "C2 guarded clarification", 19, PLUM, True)
    t(10, 426, 273, "Timestamp, color or ordinal", 16)
    line(233, 426, 269, 426, PLUM, 2, True)
    t(282, 426, 212, "Answer directly", 17, NAVY, True)
    t(10, 467, 210, "Unclear reference", 16)
    line(233, 467, 269, 467, PLUM, 2, True)
    t(282, 467, 220, "Ask which one", 17, PLUM, True)
    t(282, 495, 238, "Preserve intent in rewrite", 16)
    line(496, 426, 520, 426, PLUM, 2)
    line(496, 495, 520, 495, PLUM, 2)
    line(520, 426, 520, 495, PLUM, 2)
    line(520, 455, 550, 455, PLUM, 2, True)
    b(558, 393, 392, 140, "EFF3F9")
    t(571, 409, 374, "Shared open VLM", 19, NAVY, True)
    t(571, 436, 374, "Qwen3-VL-4B / 8B / 30B-A3B", 16)
    t(571, 458, 374, "Gemma-3-12B", 16)
    t(571, 487, 370, "8B M3-Focus     C: sauce", 19, GREEN, True)
    t(571, 516, 370, "8B M1 (64 uniform)     B: sugar", 17, "99453E", True)
    t(10, 522, 494, "Separate policy test: paired questions at 88 s", 15, GRAY)


def cases(d):
    t, line = d.label, d.line
    for i, (title, context, color) in enumerate([
        ("(a)  Focused memory", "test_1    /    Q4    /    173 s", NAVY),
        ("(b)  Guarded clarification", "test_1    /    Dough pair    /    88 s", PLUM),
        ("(c)  Discrete counting", "test_4    /    Q27    /    127–130 s", "99453E")
    ]):
        y = 5 + 180 * i
        t(10, y+17, 275, title, 20, color, True)
        t(10, y+47, 275, context, 16, GRAY)
        if i:
            line(10, y-5, 949, y-5)
    for y, first, second in [(97, "What did I put", "in the dough?"),
                             (277, "Where did I put the", "kneaded dough?"),
                             (457, "How many wires did I", "pick from the floor?")]:
        t(10, y, 270, first, 20, INK, True)
        t(10, y+26, 270, second, 20, INK, True)
    for y, left, right, a, b, ca, cb in [
        (15, "082s_mixer", "150s_sauce2", "60–90 s   Distractor", "142–156 s   Evidence", GRAY, GOLD),
        (195, "long_041s", "round_084s", "34–48 s   Board", "80–87 s   Table", PLUM, TEAL)
    ]:
        d.photo(left, 284, y, 195, 119, ca)
        d.photo(right, 492, y, 195, 119, cb)
        t(280, y+140, 203, a, 16, GRAY, True, "center")
        t(488, y+140, 203, b, 16, BROWN if cb == GOLD else GREEN, True, "center")
    t(710, 24, 241, "8B uniform sampling", 17, GRAY, True)
    t(710, 55, 239, "M1: sugar  ×", 22, "99453E", True)
    t(710, 102, 240, "Retrieved clip_0005", 17, BROWN, True)
    t(710, 134, 240, "M3-Focus: sauce", 22, GREEN, True)
    t(902, 134, 43, "✓", 22, GREEN, True, "center", "Segoe UI Symbol")
    t(710, 207, 241, "Long or round?", 19, PLUM, True)
    t(710, 234, 241, "8B asks which piece.", 17)
    t(710, 275, 241, "Clear: “round piece”", 18, NAVY, True)
    t(710, 303, 241, "4B: skips both cases", 17, GREEN, True)
    t(710, 331, 241, "8B: asks on both", 17)
    for i, (key, label) in enumerate([("125s_cables", "125 s"), ("128s_wire1", "127.8 s"), ("129s_wire2", "129.4 s")]):
        x = 284 + i * 136
        d.photo(key, x, 380, 131, 111)
        t(x, 514, 131, label, 16, GRAY, True, "center")
    t(710, 387, 238, "8B: 2 wires", 21, "99453E", True)
    t(710, 415, 238, "Gold: 3 wires", 18, INK, True)
    t(710, 455, 241, "M3-Focus   /   n = 15", 17, NAVY, True)
    t(710, 482, 240, "100% evidence coverage", 17)
    t(710, 509, 245, "33.3–53.3% accuracy", 17, INK, True)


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
