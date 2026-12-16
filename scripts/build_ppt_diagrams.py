"""Build editable 16:9 evidence plates with python-pptx; export with LibreOffice or Windows PowerPoint."""
from io import BytesIO
import json
import shutil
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
    office = os.getenv("SOFFICE") or shutil.which("soffice") or shutil.which("libreoffice")
    if not office and Path("C:/Program Files/LibreOffice/program/soffice.exe").exists():
        office = "C:/Program Files/LibreOffice/program/soffice.exe"
    if office:
        profile = (pdf.parent / "profile").as_uri()
        subprocess.run([office, f"-env:UserInstallation={profile}", "--headless",
                        "--convert-to", "pdf:impress_pdf_Export", "--outdir", str(pdf.parent),
                        str(pptx)], check=True, timeout=90)
        (pdf.parent / pptx.with_suffix(".pdf").name).replace(pdf)
        return
    print("LibreOffice unavailable; exporting via PowerPoint.")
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


def q4_predictions():
    with (RES / "8b/rq1/predictions.jsonl").open(encoding="utf8") as source:
        rows = {r["method"]: r for r in map(json.loads, source)
                if r["question_id"] == "e4cf448f-e442-4e19-bf87-1eee8fbf59d8_q04"}
    base, focus = rows["M1"], rows["M3-Focus"]
    assert (base["predicted"], focus["predicted"], focus["gold"]) == ("B", "C", "C")
    assert focus["evidence_ids"][1].endswith("clip_0005")
    return base, focus


def method(d):
    t, box, line = d.label, d.box, d.line
    base, focus = q4_predictions()
    t(10, 17, 210, "test_1.mp4 · Q4", 17, NAVY, True)
    t(214, 17, 494, "What did I put in the dough?", 22, INK, True, "center")
    t(720, 17, 230, "Causal cutoff   t = 173 s", 17, CRIMSON, True, "right")
    for x, key, caption, hue in [
        (10, "082s_mixer", "82 s · Dough prep", GRAY),
        (242, "145s_sauce", "145 s · Tomato sauce", BROWN),
        (474, "172s_query", "172 s · Active clip", GREEN),
        (727, "195s_future", "195 s · Future", CRIMSON),
    ]:
        d.photo(key, x, 36, 223, 99, future=x == 727)
        t(x, 148, 223, caption, 16, hue, True, "center")
    line(712, 33, 712, 160, CRIMSON, 2, dashed=True)
    box(760, 69, 157, 32, WHITE)
    t(760, 85, 157, "Locked: c.end > t", 16, CRIMSON, True, "center")

    # Both input paths terminate at the focused readout, never at the baseline.
    for x, color in [(353, NAVY), (585, GREEN)]:
        line(x, 160, x, 178, color, 2, True)
    box(10, 180, 507, 100, "F0F4FA")
    box(526, 180, 424, 100, "E9F6F2")
    t(21, 196, 485, "A   Completed clips · caption index (c.end ≤ t)", 18, NAVY, True)
    t(21, 228, 178, "BM25 + Qwen3-Emb", 16, INK, True)
    line(192, 228, 222, 228, NAVY, 2, True)
    t(234, 228, 48, "RRF", 16, NAVY, True)
    line(278, 228, 311, 228, NAVY, 2, True)
    t(324, 228, 180, "Listwise reranking", 16, INK, True)
    box(20, 247, 487, 26, "FCEAC0")
    t(21, 260, 485, "Rank 2 of 3:  clip_0005   ·   120–150 s   ·   Add sauce", 16, BROWN, True, "center")
    t(538, 196, 401, "B   Live frames (τ ≤ t)", 18, GREEN, True)
    t(538, 227, 401, "150–173 s prefix bypasses the caption index.", 16, INK)
    t(538, 259, 401, "Last 35 s + 6 global anchors", 16, GREEN, True)
    line(431, 280, 431, 291, NAVY, 2)
    line(431, 291, 614, 291, NAVY, 2)
    line(614, 291, 614, 306, NAVY, 2, True)
    line(824, 280, 824, 306, GREEN, 2, True)
    t(10, 302, 405, "Qwen3-VL-8B · representative crops", 15, GRAY, True)
    for x, row, title, key, answer, color, fill in [
        (10, base, "M1 uniform", "q4_uniform", "B: sugar", CRIMSON, "FBECEB"),
        (490, focus, "M3-Focus", "q4_focus", "C: sauce", GREEN, "E0F5ED"),
    ]:
        n = row["frames_used"]
        spec = f"{n} frames" if row is base else f"{n} unique frames"
        t(x, 326, 460, f"{title}  ·  {spec}", 19, color, True)
        d.photo(key, x, 342, 460, 72)
        box(x, 420, 460, 35, fill)
        tok, sec = row["total_tokens"], row["total_ms"] / 1000
        cost = f"{tok:,} tok   ·   {sec:.3f} s"
        if row is focus:
            cost = (f"{tok:,} tok ({tok/base['total_tokens']-1:.1%})  ·  "
                    f"{sec:.3f} s ({row['total_ms']/base['total_ms']-1:.1%})")
        t(x+8, 437, 322, cost, 15, INK, True)
        line(x+323, 437, x+349, 437, color, 2, True)
        t(x+356, 437, 100, answer, 19, color, True, "center")

    box(10, 464, 940, 71, "F6F2FB")
    t(22, 484, 180, "C2 · Scope guard", 18, PLUM, True)
    t(22, 513, 180, "Decision rule", 15, GRAY)
    for cy, text, result in [(483, "Clear: “round piece”", "Answer directly"),
                             (515, "Ambiguous: “kneaded dough”", "Ask once")]:
        t(205, cy, 240, text, 16, INK, True)
        line(446, cy, 474, cy, PLUM, 2, True)
        t(485, cy, 154, result, 16, PLUM, True)
    line(569, 515, 603, 515, PLUM, 2, True)
    t(615, 515, 115, "Intent check", 16, PLUM, True)
    line(726, 515, 755, 515, PLUM, 2, True)
    t(767, 515, 175, "Accept rewrite", 16, PLUM, True)


def cases(d):
    t, box, line = d.label, d.box, d.line
    panels = [
        ("(a) Distractor dilution", "test_1 · Q4 · 173 s", "What did I put", "in the dough?",
         "Retrieval brings the sauce into focus", NAVY),
        ("(b) Ambiguity guard", "test_1 · Pair · 88 s", "Where did I put the", "kneaded dough?",
         "Fewer interruptions can mean more misses", PLUM),
        ("(c) Counting ceiling", "test_4 · Q27 · 127–130 s", "How many wires did I", "pick from the floor?",
         "Seeing the interval does not ensure an exact count", CRIMSON),
    ]
    for i, (title, context, q1, q2, finding, color) in enumerate(panels):
        y = 180*i
        if i:
            line(8, y, 952, y)
        t(8, y+20, 248, title, 19, color, True)
        t(8, y+48, 248, context, 16, GRAY)
        t(8, y+94, 248, q1, 20, INK, True)
        t(8, y+120, 248, q2, 20, INK, True)
        t(256, y+20, 695, finding, 19, color, True)
        line(644, y+97, 677, y+97, color, 2.5, True)
    for y, keys in [(37, [("082s_mixer", "82 s · Dough prep", GRAY),
                          ("150s_sauce2", "150 s · Sauce", BROWN)]),
                    (217, [("long_041s", "Long · Board", PLUM),
                           ("round_084s", "Round · Table", GREEN)]),
                    (397, [("125s_cables", "125 s", GRAY), ("128s_wire1", "127.8 s", GRAY),
                           ("129s_wire2", "129.4 s", GRAY)])]:
        step = 384 / len(keys)
        for i, (key, caption, hue) in enumerate(keys):
            x = 256 + i*step
            d.photo(key, x, y, step-8, 104)
            box(x, y+104, step-8, 27, hue)
            t(x, y+117, step-8, caption, 16, WHITE, True, "center")
    for y, heading, result, color in [
        (49, "M1 · 64 uniform frames", "B: sugar", CRIMSON),
        (113, "M3-Focus · clip_0005", "C: sauce", GREEN),
        (229, "4B skips both questions", "Misses the ambiguity", CRIMSON),
        (293, "8B asks on both", "Interrupts on “round piece”", PLUM),
        (409, "8B M3-Focus · wire pickups", "Predicted 2, gold 3", CRIMSON),
        (473, "100% coverage · 15 items", "33.3–53.3% accuracy", NAVY),
    ]:
        t(691, y, 260, heading, 16, INK, True)
        box(690, y+14, 262, 33, {CRIMSON: "FBECEB", GREEN: "E0F5ED",
                                 PLUM: "F5EFFA", NAVY: "EAF1FA"}[color])
        t(698, y+30, 248, result, 18, color, True)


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
            dest_pdf = out / (name + ".pdf")
            writer.write(dest_pdf)
            subprocess.run(["pdftoppm", "-singlefile", "-png", "-r", "216",
                            str(dest_pdf), str(out / name)], check=True)
            for ext in (".pdf", ".png"):
                shutil.copy2(out / (name + ext), SRC / (name + ext))


if __name__ == "__main__":
    main()
