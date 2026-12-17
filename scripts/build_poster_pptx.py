"""Build an editable A2 poster with a native CUHK-SZ frame and modern body."""
from io import BytesIO
import json

import pymupdf
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR, MSO_AUTO_SIZE
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Mm, Pt

from build_ppt_diagrams import ROOT, presentation

POSTER = ROOT / "deliverables/poster"
FIG = POSTER / "figures"
STEM = POSTER / "C4_EgoMemory_Poster_A2"
PLUM, PURPLE, TEAL = "5B2D82", "6E359B", "0F766E"
INK, SLATE, MIST, BORDER = "22272E", "4B5563", "F6F5FA", "DBD6E5"
PALE_TEAL, PALE_PLUM, WHITE, GRAY, RULE = "EAF5F2", "F3EFF8", "FFFFFF", "7A7D85", "D7D8DC"


def color(value):
    return RGBColor.from_string(value)


class Poster:
    def __init__(self, shapes):
        self.s = shapes

    def box(self, x, y, w, h, fill, edge=None, radius=False, width=.55):
        kind = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
        shape = self.s.add_shape(kind, Mm(x), Mm(y), Mm(w), Mm(h))
        shape.shadow.inherit = False
        shape.fill.solid()
        shape.fill.fore_color.rgb = color(fill)
        if radius:
            shape.adjustments[0] = .03
        if edge:
            shape.line.color.rgb = color(edge)
            shape.line.width = Pt(width)
        else:
            shape.line.fill.background()
        return shape

    def line(self, x, y, x2, y2, hue=BORDER, width=.5):
        shape = self.s.add_connector(1, Mm(x), Mm(y), Mm(x2), Mm(y2))
        shape.line.color.rgb = color(hue)
        shape.line.width = Pt(width)

    def arrow(self, x, y, x2, y2, hue=TEAL, width=1.0):
        connector = self.s.add_connector(1, Mm(x), Mm(y), Mm(x2), Mm(y2))
        connector.line.color.rgb = color(hue)
        connector.line.width = Pt(width)
        line = connector._element.spPr.ln
        head = OxmlElement("a:tailEnd")
        head.set("type", "triangle")
        line.append(head)

    def text(self, x, y, w, h, value, size=10.5, hue=INK, bold=False,
             align="left", wrap=False, anchor=MSO_ANCHOR.MIDDLE):
        shape = self.s.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
        frame = shape.text_frame
        frame.clear()
        frame.margin_left = frame.margin_right = Mm(.2)
        frame.margin_top = frame.margin_bottom = 0
        frame.word_wrap = wrap
        frame.auto_size = MSO_AUTO_SIZE.NONE
        frame.vertical_anchor = anchor
        for i, content in enumerate(value.split("\n")):
            para = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            para.text = content
            para.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER,
                              "right": PP_ALIGN.RIGHT}[align]
            para.font.name = "Arial"
            para.font.size = Pt(size)
            para.font.bold = bold
            para.font.color.rgb = color(hue)
        return shape

    def image(self, filename, x, y, w, h=None, pdf=False, hyperlink=None, center=False):
        path = FIG / filename
        stream = None
        if pdf:
            doc = pymupdf.open(path)
            page = doc[0]
            scale = (w * 300 / 25.4) / page.rect.width
            pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
            stream = BytesIO(pix.tobytes("png"))
            nat_w, nat_h = pix.width, pix.height
            doc.close()
        else:
            from PIL import Image
            with Image.open(path) as im:
                nat_w, nat_h = im.size
        if h is not None:
            ratio = min(w / nat_w, h / nat_h)
            draw_w, draw_h = nat_w * ratio, nat_h * ratio
            if center:
                x = x + (w - draw_w) / 2
                y = y + (h - draw_h) / 2
        else:
            draw_w, draw_h = w, w * nat_h / nat_w
        shape = self.s.add_picture(stream or str(path), Mm(x), Mm(y),
                                   width=Mm(draw_w), height=Mm(draw_h))
        if hyperlink:
            shape.click_action.hyperlink.address = hyperlink
        return shape

    def card(self, x, y, w, h, number, title, size=16.5):
        self.box(x, y, w, h, WHITE, BORDER, True)
        self.box(x, y, w, 11, PLUM, radius=True)
        self.text(x + 5, y + 1.2, w - 10, 8.6, f"{number}  {title}", size, WHITE, True)


def style_table(p, x, y, w, h, rows, col_widths, highlight_color, font_size,
                left_cols=2, highlight_index=2, seamless=False):
    if seamless:
        p.box(x, y + h * highlight_index / len(rows), w, h / len(rows),
              highlight_color, radius=True)
    table = p.s.add_table(len(rows), len(col_widths), Mm(x), Mm(y), Mm(w), Mm(h)).table
    for column, width in zip(table.columns, col_widths, strict=True):
        column.width = Mm(width)
    for i, values in enumerate(rows):
        for j, value in enumerate(values):
            cell = table.cell(i, j)
            cell.text = value
            cell.margin_left = cell.margin_right = Mm(.7)
            cell.margin_top = cell.margin_bottom = Mm(.15)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if seamless and i == highlight_index:
                cell.fill.background()
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = color(highlight_color if i == highlight_index else WHITE)
            props = cell._tc.get_or_add_tcPr()
            for side in ("L", "R", "T", "B"):
                edge = OxmlElement(f"a:ln{side}")
                edge.append(OxmlElement("a:noFill"))
                props.append(edge)
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if j < left_cols else PP_ALIGN.RIGHT
            para.font.name = "Arial"
            para.font.size = Pt(font_size)
            para.font.bold = (i == 0) or (i == highlight_index) or (left_cols == 2 and j == 3)
            para.font.color.rgb = color(INK)
    for yy in (y, y + h / len(rows), y + h):
        line = p.s.add_connector(1, Mm(x), Mm(yy), Mm(x + w), Mm(yy))
        line.line.color.rgb = color(INK)
        line.line.width = Pt(.75 if yy != y + h / len(rows) else .4)


def build():
    # Validate headline metrics against frozen analysis_summary.json.
    summary = json.loads((ROOT / "results/groundvqa/test/analysis_summary.json").read_text(encoding="utf8"))
    expected = [("4B", "M3-Focus", 55.33), ("8B", "M3-Focus", 60.00),
                ("30B-A3B", "M2-causal", 59.33), ("Gemma-3-12B", "M3-Focus", 50.00)]
    for key, method, acc in expected:
        metrics = {m["method"]: m["accuracy"] * 100 for m in summary["models"][key]["metrics"]}
        if round(metrics[method], 2) != acc:
            raise ValueError(f"Poster table disagrees with analysis data: {key}")

    deck = presentation(420 * 72 / 25.4, 594 * 72 / 25.4)
    deck.slide_width, deck.slide_height = Mm(420), Mm(594)
    p = Poster(deck.slides.add_slide(deck.slide_layouts[6]).shapes)

    # Official CUHK-SZ course header & footer shell aligned to template slide.
    p.image("cuhksz_logo.png", 8, 4.2, 92)
    p.box(112, 0, 308, 16.5, PURPLE)
    p.text(114, 3.8, 304, 9,
           "CSC5051 / CSC6052 / MDS5110 · Natural Language Processing · Track C4 · Group 136",
           15.5, WHITE, True, "center")
    p.text(30, 19.5, 360, 31,
           "EgoMemory: Causal Video Memory and\nSelective Clarification for Wearable Assistants",
           32, INK, True, "center", wrap=True)
    p.text(30, 54, 360, 9.5, "Authors: Shaoyan Wang, Chen Wang, Bin Xu", 18, INK, True, "center")
    p.text(30, 65.5, 360, 9, "Student IDs: 226040446, 226040633, 226040604",
           16.5, INK, True, "center")
    p.box(8, 80, 404, 1, RULE)
    p.box(344, 80, 68, 1, PURPLE)
    p.box(0, 581, 155, 13, GRAY)
    p.box(155, 581, 265, 13, PURPLE)
    p.text(6, 582.5, 143, 10, "Group 136 · C4-EgoMemory", 15, WHITE, True, "center")
    p.text(161, 582.5, 253, 10, "NLP Course of CUHK-SZ",
           15, WHITE, True, "center")

    p.box(8, 82, 404, 494, MIST)

    # Band 1: Four-metric KPI ribbon.
    p.box(10, 84, 400, 22, PLUM, radius=True)
    for x in (110, 210, 310):
        p.line(x, 87, x, 103, "8A62A9", .55)
    kpis = [
        ("60.0%", "8B accuracy · +6.7 pts over 64f M1"),
        ("2.1×–4.6×", "Fewer input tokens · 4 vision models"),
        ("1.7×–6.5×", "Faster answers · 2 model families"),
        ("7.1%–14.3%", "Extra asks on clear queries (vs. 100%)"),
    ]
    for i, (metric, caption) in enumerate(kpis):
        x = 10 + i * 100
        p.text(x + 2, 85.5, 96, 11, metric, 25, WHITE, True, "center")
        p.text(x + 2, 96.5, 96, 8, caption, 11.0, WHITE, False, "center")

    # Band 2: Card 01 (Problem, Method & Setup) + Card 02 (Method).
    p.card(10, 110, 129, 164, "01", "Problem, Method & Setup")
    p.text(15, 123, 119, 14,
           "Question: How can a wearable assistant answer from past video without future frames? Uniform 64f (M1) wastes 12.5k–17.5k tokens; text captions alone lose visual detail (45.3%, tied with 1-frame M0).",
           10.3, INK, False, wrap=True, anchor=MSO_ANCHOR.TOP)
    p.image("smart_glasses_pov.png", 16, 138, 54, 22, center=True)
    p.image("causal_memory_motif.png", 79, 138, 54, 22, center=True)
    p.text(14, 160.5, 58, 7, "F(t) = {τ | 0 ≤ τ ≤ t}", 11.5, PLUM, True, "center")
    p.text(14, 167, 58, 6, "Visible frames (up to query time t)", 10.2, SLATE, False, "center")
    p.text(77, 160.5, 58, 7, "Eligible(t) = {c | c.end ≤ t}", 11.5, TEAL, True, "center")
    p.text(77, 167, 58, 6, "Finished 30s clips only (no future leak)", 10.2, SLATE, False, "center")
    p.line(15, 176, 134, 176, BORDER, .5)
    for i, (x, title, body, hue) in enumerate([
        (33, "Index", "Caption 30s clips\n(16f, 8B model)\n648k tok/h · 1.3 MB", PLUM),
        (74.5, "Retrieve", "Merge BM25 + dense\nranks via RRF\nRerank top-8 → 3", PURPLE),
        (116, "Focus (M3)", "6 global + 3×5 clip\n+ 7 recent (last 35s)\n<25f (max 27)", TEAL),
    ]):
        p.box(x - 18, 181, 36, 29, "FAF9FC", BORDER, radius=True, width=.45)
        dot = p.s.add_shape(MSO_SHAPE.OVAL, Mm(x-3), Mm(178), Mm(6), Mm(6))
        dot.fill.solid(); dot.fill.fore_color.rgb = color(hue); dot.line.fill.background()
        p.text(x-3, 178, 6, 6, str(i+1), 10.5, WHITE, True, "center")
        p.text(x-18, 185, 36, 6, title, 10.8, hue, True, "center")
        p.text(x-18, 192, 36, 18, body, 10.2, INK, False, "center", True, MSO_ANCHOR.TOP)
    p.arrow(51.2, 195.5, 56.3, 195.5, PLUM, .9)
    p.arrow(92.7, 195.5, 97.8, 195.5, PLUM, .9)
    p.box(14, 214, 121, 27, PALE_PLUM, radius=True)
    p.box(14, 214, 1.8, 27, PLUM, radius=True)
    p.text(19, 215.5, 113, 5.5, "Key Results & Honest Limit", 11.2, PLUM, True)
    p.text(19, 221.5, 113, 18.5,
           "• +6.0 to +10.0 pts over 64f M1 across 4 VLMs (2.1–4.6× fewer tok).\n"
           "• 30B-A3B (3B active) ties 8B dense (89 vs. 90/150) at 0.85s.\n"
           "• Limit: Counting stays 33–53%; 4B misses 85.7% of ambiguities.",
           9.8, INK, False, wrap=True, anchor=MSO_ANCHOR.TOP)
    p.box(14, 245, 121, 24, PALE_TEAL, radius=True)
    p.text(18, 247, 113, 5.5, "Evaluation Setup (temp = 0)", 11.2, TEAL, True)
    for x in (55, 95):
        p.line(x, 253, x, 266.5, "A8CCC4", .5)
    for x, title, body in [(35,"25 Videos","150 QA \u00b7 3.25 h"),(75,"14 Pairs","Ambiguity Test-28"),(115,"4 VLMs","2 families \u00b7 8B index")]:
        p.text(x-19,253.5,38,6,title,11,TEAL,True,"center")
        p.text(x-19,261,38,6,body,10.5,INK,False,"center")

    p.card(143, 110, 267, 164, "02", "Method: Past-Only Retrieval & Focused Frames")
    p.image("fig_method_overview.pdf", 147, 124, 259, 147, pdf=True, center=True)

    # Band 3: Card 03 (7-Col Table + Ablation + Break-Even) + Card 04 (Guards + Policy Table).
    p.card(10, 279, 238, 152, "03", "Results: Accuracy, Cost & Speed across 4 Models (Test-150)")
    p.image("poster_pareto.pdf", 15, 292, 228, 58, pdf=True, center=True)
    t3_rows = [
        ["Model", "Best", "M1 → Best", "Gain", "Hit (%)", "Tokens", "Latency"],
        ["Qwen3-VL-4B", "M3-Focus", "46.00 → 55.33", "+9.33*", "94.67", "6.0k (2.1×)", "4.79s (1.7×)"],
        ["Qwen3-VL-8B", "M3-Focus", "53.33 → 60.00", "+6.67", "94.00", "6.0k (2.1×)", "4.58s (3.0×)"],
        ["Qwen3-VL-30B-A3B (3B)", "M2-causal", "49.33 → 59.33", "+10.00*", "70.67", "2.7k (4.6×)", "0.85s (5.2×)"],
        ["Gemma-3-12B", "M3-Focus", "44.00 → 50.00", "+6.00", "94.67", "7.9k (2.2×)", "26.10s (6.5×)"],
    ]
    style_table(p, 15, 352.5, 228, 34, t3_rows, [49, 24, 37, 21, 19, 39, 39], PALE_TEAL, 10.8, left_cols=2, highlight_index=2, seamless=True)
    p.text(15, 388.5, 228, 5.5,
           "*McNemar p < 0.05 vs. M1 · 30B-A3B activates 3B params/token (MoE): ties 8B dense within 1/150 QA (89 vs. 90) at 5.4× lower latency.",
           9.4, SLATE)
    p.image("poster_ablation.pdf", 15, 396.5, 228, 31, pdf=True, center=True)

    p.card(252, 279, 158, 152, "04", "When to Ask? Clarification (Test-28)")
    p.image("poster_clarification.pdf", 257, 293, 148, 47, pdf=True, center=True)
    p.box(257, 344, 148, 25, PALE_TEAL, radius=True)
    flow_nodes = [
        (259, 351, 23, 11, "Query + 24f", WHITE, "A7CFC6", TEAL),
        (287, 351, 36, 11, "Specific cue?\ntime / color / order", "D6EFE9", TEAL, TEAL),
        (347, 346, 56, 8.5, "Yes · Answer now", PALE_PLUM, "A68BC1", PLUM),
        (327, 359, 26, 8, "No · Ask once", WHITE, "A7CFC6", TEAL),
        (357, 359, 24, 8, "Keep intent", WHITE, "A7CFC6", TEAL),
        (385, 359, 18, 8, "Rewrite", TEAL, TEAL, WHITE),
    ]
    for x, y, w, h, label, bg, edge, fg in flow_nodes:
        p.box(x, y, w, h, bg, edge, radius=True, width=.5)
        p.text(x+.3, y+.3, w-.6, h-.6, label, 9.8,
               fg, True, "center", wrap=True)
    p.arrow(282, 356.5, 287, 356.5, TEAL, .8)
    p.arrow(323, 356.5, 334, 356.5, TEAL, .8)
    p.line(334, 356.5, 334, 350.25, TEAL, .8)
    p.arrow(334, 350.25, 347, 350.25, TEAL, .8)
    p.line(323, 356.5, 323, 363, TEAL, .8)
    p.arrow(323, 363, 327, 363, TEAL, .8)
    p.arrow(353, 363, 357, 363, TEAL, .8)
    p.arrow(381, 363, 385, 363, TEAL, .8)
    t4_rows = [
        ["Policy (4 models)", "Acc. (%)", "Extra (%)", "Missed (%)"],
        ["Guess (C0)", "53.6–57.1", "0.0", "100.0"],
        ["Always Ask (C1)", "50.0–67.9", "100.0", "0.0"],
        ["Rule-gated (C2)", "57.1–60.7", "7.1–14.3", "14.3 / 85.7*"],
        ["Frame-gated (C2+)", "50.0–57.1", "0.0–7.1", "28.6–85.7"],
    ]
    style_table(p, 257, 373, 148, 32, t4_rows, [52, 32, 30, 34], PALE_PLUM, 10.6, left_cols=1, highlight_index=3, seamless=True)
    p.box(257, 408, 148, 18, PALE_PLUM, radius=True)
    p.text(259, 410.5, 144, 6, "C2 cuts extra asks 86–93%; always asking hurts 8B (50.0%).",
           10.5, PLUM, True, "center")
    p.text(259, 417.5, 144, 6, "Missed ambiguities: 14.3% on 8B/30B/Gemma, 85.7% on 4B.",
           10.5, PLUM, True, "center")

    # Band 4: Card 05 (Qualitative) + Card 06 (Diagnostics, Scaling, Privacy & QRs).
    p.card(10, 436, 216, 134, "05", "Qualitative Cases: Wins & Failure Mode (Ego4D)")
    p.image("fig_qualitative_cases.pdf", 15, 450, 206, 117, pdf=True, center=True)

    p.card(230, 436, 180, 134, "06", "Error Analysis, 7-Day Scaling & Code")
    p.image("poster_diagnostics.pdf",235,450,170,70,pdf=True,center=True)
    p.box(235,524,92,42,PALE_TEAL,radius=True)
    p.text(239,527,84,7,"Privacy & Reproducibility",11.5,TEAL,True)
    p.text(239,534.5,84,29,"• Demo stops strictly at query time t.\n• No video upload; repo stores text logs only.\n• All 4 models run greedily at temp = 0.\n• Code, replay scripts & logs are on GitHub.",10.2,INK,wrap=True,anchor=MSO_ANCHOR.TOP)
    p.box(331.5, 523.5, 35, 35, WHITE, BORDER, radius=True, width=.55)
    p.box(370.5, 523.5, 35, 35, WHITE, BORDER, radius=True, width=.55)
    p.image("qr_demo.png", 333, 525, 32, 32,
            hyperlink="https://xubin04.github.io/C4-EgoMemory/")
    p.image("qr_github.png", 372, 525, 32, 32,
            hyperlink="https://github.com/xubin04/C4-EgoMemory/")
    p.text(331.5, 560, 35, 6.5, "EgoMemory Demo", 10.5, PLUM, True, "center")
    p.text(370.5, 560, 35, 6.5, "EgoMemory GitHub", 10.5, PLUM, True, "center")

    deck.save(STEM.with_suffix(".pptx"))


if __name__ == "__main__":
    build()
