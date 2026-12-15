"""Build the native A2 poster from poster.tex after compiling its PDF.

Requires python-pptx, pypdf, Pillow, PyMuPDF and qrcode. The four figure
pictures come from the synced PDFs. All other text and the table stay native.
"""
from io import BytesIO
import json
import re

import pymupdf
import qrcode
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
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

    table = canvas.s.add_table(5, 5, Mm(16), Mm(480), Mm(184), Mm(52)).table
    table.first_row = table.horz_banding = False
    for col, width in zip(table.columns, (58, 36, 27, 29, 34)):
        col.width = Mm(width)
    header = ["Model", "Readout", "M1 (%)", "Best (%)", "Gain (pts)"]
    for i, values in enumerate([header] + rows):
        for j, value in enumerate(values):
            cell = table.cell(i, j)
            cell.margin_left = cell.margin_right = Mm(.7)
            cell.margin_top = cell.margin_bottom = 0
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(WHITE)
            cell.text = value
            para = cell.text_frame.paragraphs[0]
            para.alignment = PP_ALIGN.LEFT if j < 2 else PP_ALIGN.RIGHT
            para.font.name = "Arial"
            para.font.size = Pt(14)
            para.font.bold = i == 0 or j == 3
            para.font.color.rgb = rgb(colors["Ink"])
    for y in (480, 490.4, 532):
        canvas.line(16*MM, y*MM, 200*MM, y*MM, colors["Ink"], 1 if y != 490.4 else .6)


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
    for x, y, height, title in re.findall(r"^\\panel{(\d+)}{(\d+)}{(\d+)}{(.+)}", src, re.M):
        x, y, h = [int(v)*MM for v in (x, y, height)]
        d.box(x, y, 196*MM, h, WHITE, colors["Frame"])
        d.box(x, y, 196*MM, 16*MM, colors["Parchment"], colors["Frame"])
        d.label(x, y+8*MM, 196*MM, title, 22, colors["Bronze"], True, "center")
    for anchor, xx, yy, size, color, raw in re.findall(
            r"^\\txt{(\w+)}{([\d.]+)}{([\d.]+)}{([\d.]+)}{(\w+)}{(.+)}$", src, re.M):
        x, y = float(xx), float(yy)
        width = min(x, 420-x)*2 if anchor == "center" else (108 if y < 20 else 184)
        label = raw.replace(r"\%", "%")
        strong = re.fullmatch(r"\\textbf{([^}]+)}(.*)", label)
        if strong:
            label = "".join(strong.groups())
        shape = d.label((x-width/2 if anchor == "center" else x)*MM, y*MM, width*MM,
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
    d.line(220*MM, 513*MM, 404*MM, 513*MM, colors["Rule"], 1)
    for x, name, label, url in re.findall(r"^\\linkqr{(\d+)}{(\w+)}{([^}]+)}{([^}]+)}", src, re.M):
        path = FIG / (name + ".png")
        qrcode.make(url, box_size=16).save(path)
        pic = d.s.add_picture(str(path), Mm(int(x)-20), Mm(515), Mm(40))
        pic.click_action.hyperlink.address = url
        d.label((int(x)-45)*MM, 562*MM, 90*MM, label, 16, colors["Plum"], True, "center")
    deck.save(STEM.with_suffix(".pptx"))


if __name__ == "__main__":
    main()
