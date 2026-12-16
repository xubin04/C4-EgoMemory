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


def style_table(p, x, y, w, h, rows, col_widths, highlight_row, font_size, left_cols=2):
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
            cell.fill.solid()
            cell.fill.fore_color.rgb = color(highlight_row if i == 2 else (PALE_PLUM if highlight_row == PALE_PLUM and i == 3 else WHITE))
            props = cell._tc.get_or_add_tcPr()
            for side in ("L", "R", "T", "B"):
                edge = OxmlElement(f"a:ln{side}")
                edge.append(OxmlElement("a:noFill"))
                props.append(edge)
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if j < left_cols else PP_ALIGN.RIGHT
            para.font.name = "Arial"
            para.font.size = Pt(font_size)
            para.font.bold = (i == 0) or (i == (3 if highlight_row == PALE_PLUM else 2)) or (left_cols == 2 and j == 3)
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

    # Official CUHK-SZ course header & footer shell.
    p.image("cuhksz_logo.png", 8, 4.8, 90)
    p.box(148, 5, 264, 12.5, PURPLE)
    p.text(101, 7.3, 47, 8, "School of Data Science", 11.5, PLUM)
    p.text(150, 7.3, 260, 8,
           "CSC5051 / CSC6052 / MDS5110 · Natural Language Processing · Track C4",
           15.5, WHITE, True, "center")
    p.text(30, 22, 360, 31,
           "EgoMemory: Causal Episodic Memory and\nGuarded Clarification for Wearable Video Assistants",
           32, INK, True, "center", wrap=True)
    p.text(30, 55, 360, 10, "Authors: Shaoyan Wang, Chen Wang, Bin Xu", 18, INK, True, "center")
    p.text(30, 66, 360, 9, "Group 136 · Student IDs: 226040446, 226040633, 226040604",
           16, INK, True, "center")
    p.box(8, 80, 404, 1, RULE)
    p.box(344, 80, 68, 1, PURPLE)
    p.box(8, 576, 147, 12, GRAY)
    p.box(155, 576, 257, 12, PURPLE)
    p.text(15, 577, 133, 10, "C4-EgoMemory", 15, WHITE, True, "center")
    p.text(162, 577, 243, 10, "Natural Language Processing at CUHK-SZ",
           15, WHITE, True, "center")

    p.box(8, 82, 404, 492, MIST)

    # Band 1: Four-metric KPI ribbon.
    p.box(10, 84, 400, 22, PLUM, radius=True)
    for x in (110, 210, 310):
        p.line(x, 87, x, 103, "8A62A9", .55)
    kpis = [
        ("60.0%", "8B M3-Focus · +6.67 pts vs. M1"),
        ("2.1×–4.6×", "Fewer query tokens · 4 VLMs"),
        ("1.7×–6.5×", "Lower median latency · 2 families"),
        ("7.1%–14.3%", "Extra asks (C2) · down from 100%"),
    ]
    for i, (metric, caption) in enumerate(kpis):
        x = 10 + i * 100
        p.text(x + 2, 85.5, 96, 11, metric, 25, WHITE, True, "center")
        p.text(x + 2, 96.5, 96, 8, caption, 11.5, WHITE, False, "center")

    # Band 2: Card 01 (Problem, Algorithm & Setup) + Card 02 (Architecture).
    p.card(10, 110, 129, 164, "01", "Problem, Algorithm & Setup")
    p.text(15, 123, 119, 14,
           "Why Causal Memory? Uniform 64f (M1) spends 12.5k–17.5k tokens yet floods VLMs with distractors; captions alone (M2-text) tie 1-frame M0 (45.3%) by losing visual detail.",
           10.5, INK, False, wrap=True, anchor=MSO_ANCHOR.TOP)
    p.image("smart_glasses_pov.png", 16, 138, 54, 22, center=True)
    p.image("causal_memory_motif.png", 79, 138, 54, 22, center=True)
    p.text(14, 160.5, 58, 7, "F(t) = {τ | 0 ≤ τ ≤ t}", 11.5, PLUM, True, "center")
    p.text(14, 167, 58, 6, "Visible frames (with active tail)", 9.5, SLATE, False, "center")
    p.text(77, 160.5, 58, 7, "Eligible(t) = {c | c.end ≤ t}", 11.5, TEAL, True, "center")
    p.text(77, 167, 58, 6, "Completed 30s clips only", 9.5, SLATE, False, "center")
    p.line(15, 176.5, 134, 176.5)
    p.text(15, 178, 119, 7, "Causal Indexing & Focused Budget", 12, PLUM, True)
    p.text(15, 185, 119, 36,
           "• Index: 8B captions 30s clips from 16f (648k tok/h, 1.3 MB)\n• Retrieve: BM25 + Qwen3-Emb → RRF 1/(60+r) → rerank top-8→3\n• Budget: 6 global + 3×5 clip + 7 tail (last 35s) → <25f (max 27)",
           10.5, INK, wrap=True, anchor=MSO_ANCHOR.TOP)
    p.box(14, 225, 121, 45, PALE_TEAL, radius=True)
    p.text(18, 227, 113, 7, "Evaluation Setup (temp = 0, Frozen Splits)", 11.8, TEAL, True)
    p.text(18, 234.5, 113, 33,
           "• GroundVQA Test-150: 25 Ego4D videos, 150 QA (3.25 h)\n• Ambiguity Test-28: 14 matched clear/ambiguous pairs\n• Backbones: Qwen3-VL-4B/8B/30B-A3B & Gemma-3-12B",
           10.3, INK, wrap=True, anchor=MSO_ANCHOR.TOP)

    p.card(143, 110, 267, 164, "02", "Causal retrieval & focused readout")
    p.image("fig_method_overview.pdf", 147, 124, 259, 147, pdf=True, center=True)

    # Band 3: Card 03 (7-Col Table + Ablation + Break-Even) + Card 04 (Guards + Policy Table).
    p.card(10, 279, 238, 152, "03", "Multi-Scale & Cross-Family Pareto · Test-150")
    p.image("fig1_pareto_frontier.pdf", 15, 292, 228, 66, pdf=True, center=True)
    t3_rows = [
        ["Model", "Best", "M1 → Best", "Gain", "Hit (%)", "Tokens", "Latency"],
        ["Qwen3-VL-4B", "M3-Focus", "46.00 → 55.33", "+9.33*", "94.67", "6.0k (2.1×)", "4.79s (1.7×)"],
        ["Qwen3-VL-8B", "M3-Focus", "53.33 → 60.00", "+6.67", "94.00", "6.0k (2.1×)", "4.58s (3.0×)"],
        ["Qwen3-VL-30B-A3B", "M2-causal", "49.33 → 59.33", "+10.00*", "70.67", "2.7k (4.6×)", "0.85s (5.2×)"],
        ["Gemma-3-12B", "M3-Focus", "44.00 → 50.00", "+6.00", "94.67", "7.9k (2.2×)", "26.10s (6.5×)"],
    ]
    style_table(p, 15, 360, 228, 36, t3_rows, [45, 25, 38, 22, 20, 39, 39], PALE_TEAL, 11.0, left_cols=2)
    p.box(15, 399, 228, 29, PALE_PLUM, radius=True)
    p.text(18, 400.5, 222, 26,
           "8B Ablation (Test-150): M0 45.3% → Text 45.3% → M1 53.3% → M2 54.0% → Active 55.3% → No-RR 58.7% → Focus 60.0%\nSignificance & Break-even: *McNemar p=0.024 vs. M1 (4B/30B); 8B Focus p=0.0013 vs. Text, p=0.064 vs. M1 (17 fixed, 7 regressed). Amortizes 648k tok/h at 66.4 q/h (M2-causal) and 99.7 q/h (M3-Focus).",
           10.3, INK, wrap=True, anchor=MSO_ANCHOR.TOP)

    p.card(252, 279, 158, 152, "04", "Selective Clarification · Test-28")
    p.image("fig6_rq2_clarification.pdf", 257, 292, 148, 54, pdf=True, center=True)
    p.box(257, 348, 148, 26, PALE_TEAL, radius=True)
    p.text(260, 349.5, 142, 23,
           "Two-Stage Guarded Policy (C2): (1) Lexical Guard suppresses asks if timestamp, color, or ordinal already resolves scope; (2) Intent Check verifies rewritten query keeps target attribute.",
           10.2, INK, wrap=True, anchor=MSO_ANCHOR.TOP)
    t4_rows = [
        ["Policy (4 models)", "Acc. (%)", "Extra (%)", "Missed (%)"],
        ["Guess (C0)", "53.6–57.1", "0.0", "100.0"],
        ["Always Ask (C1)", "50.0–67.9", "100.0", "0.0"],
        ["Guarded (C2)", "57.1–60.7", "7.1–14.3", "14.3 / 85.7*"],
        ["Grounded (C2+)", "50.0–57.1", "0.0–7.1", "28.6–85.7"],
    ]
    style_table(p, 257, 376, 148, 40, t4_rows, [52, 32, 30, 34], PALE_PLUM, 10.6, left_cols=1)
    p.text(255, 419, 152, 9,
           "C2 cuts extra asks 86–93%; C1 hurts 8B (50.0%); *14.3% on 8B/30B/Gemma, 85.7% on 4B.",
           10.2, PLUM, True, "center")

    # Band 4: Card 05 (Qualitative) + Card 06 (Diagnostics, Scaling, Privacy & QRs).
    p.card(10, 436, 258, 134, "05", "Qualitative evidence from Ego4D")
    p.image("fig_qualitative_cases.pdf", 15, 450, 248, 117, pdf=True, center=True)

    p.card(272, 436, 138, 134, "06", "Diagnostics, Scaling & Code")
    p.text(277, 449.5, 128, 46,
           "Error Decomposition (8B): M1 hits 144/150 yet misses 67; M3-Focus lifts hit+correct 35→62 (27 visual errors remain).\nLong Lookback (>120s, n=8): M2-causal drops to 37.5% hit; M3-Focus keeps 87.5% via RRF + reranking.\nCounting Ceiling (n=15): 100% coverage yet 33.3–53.3% acc (−3.7 to −25.9 pts vs. other; recall 47–60%).",
           10.1, INK, wrap=True, anchor=MSO_ANCHOR.TOP)
    p.line(277, 497, 405, 497)
    p.text(277, 499, 128, 20,
           "7-Day Scaling (Jake-500): 55.2% vs. 31.4% (+23.8 pts, DeepSeek-V3.2).\nPrivacy: Local video preview capped at t; text-only logs.",
           10.1, TEAL, wrap=True, anchor=MSO_ANCHOR.TOP)
    p.line(277, 520, 405, 520)
    p.image("qr_demo.png", 293, 524, 32, 32,
            hyperlink="https://xubin04.github.io/C4-EgoMemory/")
    p.image("qr_github.png", 357, 524, 32, 32,
            hyperlink="https://github.com/xubin04/C4-EgoMemory")
    p.text(279, 558, 60, 10, "Live Demo & Video", 12, PLUM, True, "center")
    p.text(343, 558, 60, 10, "GitHub Code", 12, PLUM, True, "center")

    deck.save(STEM.with_suffix(".pptx"))


if __name__ == "__main__":
    build()
