"""Build the native A2 poster from poster.tex after compiling its PDF.

Requires python-pptx, pypdf, Pillow, and PyMuPDF. The four figure
pictures come from the synced PDFs. All other text and the table stay native.
"""
from io import BytesIO
import json
import re

import pymupdf
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Pt, Mm

from build_ppt_diagrams import Canvas, ROOT, RES, presentation, rgb, WHITE

POSTER = ROOT / "deliverables/poster"
STEM = POSTER / "C4_EgoMemory_Poster_A2"
FIG = POSTER / "figures"
MM = 72 / 25.4


def picture(page, clip=None, dpi=320):
    return BytesIO(page.get_pixmap(dpi=dpi, clip=clip, alpha=False).tobytes("png"))


def summary(canvas, rows, colors):
    data = json.loads((RES / "analysis_summary.json").read_text(encoding="utf8"))
    for key, row in zip(("4B", "8B", "30B-A3B", "Gemma-3-12B"), rows, strict=True):
        metrics = {m["method"]: m["accuracy"] * 100 for m in data["models"][key]["metrics"]}
        method = max(metrics, key=metrics.get)
        best, base = metrics[method], metrics["M1"]
        expected = [method, f"{base:.2f}", f"{best:.2f}", f"{best-base:+.2f}"]
        if row[1:] != expected:
            raise ValueError(f"Check poster.tex score for {key}: expected {expected}")

    table = canvas.s.add_table(5, 5, Mm(14), Mm(357), Mm(226), Mm(41)).table
    table.first_row = table.horz_banding = False
    for col, width in zip(table.columns, (71.5, 36, 28.7, 43, 46.8)):
        col.width = Mm(width)
    header = ["Model", "Readout", "M1 (%)", "Best (%)", "Gain (pts)"]
    for i, values in enumerate([header] + rows):
        for j, value in enumerate(values):
            cell = table.cell(i, j)
            cell.margin_left = cell.margin_right = 0
            cell.margin_top = cell.margin_bottom = 0
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(WHITE)
            # Suppress PowerPoint theme borders; use only the three booktabs rules.
            props = cell._tc.get_or_add_tcPr()
            for side in ("L", "R", "T", "B"):
                line = OxmlElement("a:ln" + side)
                line.append(OxmlElement("a:noFill"))
                props.insert(0, line)
            cell.text = value
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if j < 2 else PP_ALIGN.RIGHT
            para.font.name = "Arial"
            para.font.size = Pt(16)
            para.font.bold = i == 0 or j == 3
            para.font.color.rgb = rgb(colors["Ink"])
    for y in (357, 365.7, 398):
        canvas.line(14*MM, y*MM, 240*MM, y*MM, colors["Ink"], 1 if y != 365.7 else .6)


def plain(label):
    return (label.replace(r"\%", "%").replace(r"\&", "&").replace("--", "–")
            .replace(r"$\times$", "×").replace(r"$\tau \leq$", "τ ≤")
            .replace(r"$\leq$", "≤").replace("$<$", "<"))


def main():
    src = (POSTER / "poster.tex").read_text(encoding="utf8")
    colors = dict(re.findall(r"\\definecolor{(\w+)}{HTML}{(\w+)}", src))
    deck = presentation(420*MM, 594*MM)
    deck.slide_width, deck.slide_height = Mm(420), Mm(594)
    d = Canvas(deck)
    for name, x, y, x2, y2 in re.findall(
            r"^\\fill\[(\w+)\] \(([\d.]+),([\d.]+)\) rectangle \(([\d.]+),([\d.]+)\);", src, re.M):
        x, y, x2, y2 = [float(v)*MM for v in (x, y, x2, y2)]
        d.box(x, y, x2-x, y2-y, colors[name])
    # Reuse the project's original geometric shield without rasterizing the wordmark.
    with pymupdf.open(STEM.with_suffix(".pdf")) as pdf:
        clip = pymupdf.Rect(6*MM, 2*MM, 20*MM, 18.5*MM)
        d.s.add_picture(picture(pdf[0], clip, 720), Mm(6), Mm(2), Mm(14))
    for x, y, width, title in re.findall(r"^\\strip{(\d+)}{(\d+)}{(\d+)}{(.+)}", src, re.M):
        x, y, w = [int(v)*MM for v in (x, y, width)]
        d.box(x, y, w, 12*MM, colors["Parchment"])
        d.box(x, y, 1.5*MM, 12*MM, colors["Frame"])
        d.label(x+5*MM, y+5.5*MM, w-5*MM, plain(title), 20, colors["Bronze"], True)
    for anchor, xx, yy, size, color, raw in re.findall(
            r"^\\txt{(\w+)}{([\d.]+)}{([\d.]+)}{([\d.]+)}{(\w+)}{(.+)}$", src, re.M):
        x, y = float(xx), float(yy)
        width = min(x, 420-x)*2 if anchor == "center" else (
            (132 if y < 20 else 242 if x < 242 else 408) - x)
        label = plain(raw)
        strong = re.fullmatch(r"\\textbf{([^}]+)}(.*)", label)
        if strong:
            label = "".join(strong.groups())
        # Match the optical center of the TeX labels to Arial's text box.
        shape = d.label((x-width/2 if anchor == "center" else x)*MM, y*MM - .11*float(size), width*MM,
                        label, float(size), colors[color], bool(strong),
                        "center" if anchor == "center" else "left")
        if strong and strong[2]:
            para = shape.text_frame.paragraphs[0]
            para.runs[0].text = strong[1]
            tail = para.add_run()
            tail.text = strong[2]
            tail.font.bold = False
    for x, y, width, name in re.findall(r"^\\plot{(\d+)}{(\d+)}{(\d+)}{(\w+)}", src, re.M):
        with pymupdf.open(FIG / (name + ".pdf")) as pdf:
            dpi = round(350 * int(width)*MM / pdf[0].rect.width)
            shape = d.s.add_picture(picture(pdf[0], dpi=dpi), Mm(int(x)), Mm(int(y)), Mm(int(width)))
            shape.name = name
    rows = [re.findall(r"{([^}]+)}", line) for line in src.splitlines() if line.startswith(r"\score{")]
    summary(d, rows, colors)
    for x, name, label, url in re.findall(r"^\\linkqr{(\d+)}{(\w+)}{([^}]+)}{([^}]+)}", src, re.M):
        path = FIG / (name + ".png")
        pic = d.s.add_picture(str(path), Mm(int(x)-23), Mm(512), Mm(46))
        pic.click_action.hyperlink.address = url
        d.label((int(x)-31)*MM, 565*MM, 62*MM, plain(label), 16, colors["Plum"], True, "center")
    deck.save(STEM.with_suffix(".pptx"))


if __name__ == "__main__":
    main()
