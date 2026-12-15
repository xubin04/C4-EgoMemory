# Rebuilding the EgoMemory figures

Run from the repository root on Windows with PowerPoint installed. Use Python 3.12 with
python-pptx, Pillow, pypdf, matplotlib, NumPy, PyMuPDF and qrcode. Put the TeX Live
executables on PATH. The presentation scripts and analysis script can use separate
environments. No video decoder or raw footage is required.

1. `python scripts/build_ppt_diagrams.py` creates the editable 16:9 plates and uses
   PowerPoint to export the two PDFs to `results/groundvqa/test/figures/`.
2. `python scripts/build_final_artifacts.py` rebuilds the charts from frozen results,
   refreshes the analysis and demo data, and copies all eight PDFs to both TeX projects.
3. In `deliverables/poster/`, run `pdflatex -jobname=C4_EgoMemory_Poster_A2 poster.tex`
   twice. Keep the included QR images in `figures/`.
4. Back at the root, run `python scripts/build_poster_pptx.py`. It reads the poster's
   layout commands and values, checks the table against `analysis_summary.json`,
   and crops the shield from the compiled poster. It embeds the four plots at
   print resolution. Edit the plates in the separate two-slide deck. If changing
   a QR target, repeat steps 3 and 4 so both versions use the updated code.
5. In `deliverables/report/`, run `pdflatex main.tex`, `bibtex main`, and
   `pdflatex main.tex` twice. Check pagination and inspect the final PDFs.

The JPEGs are illustrative crops, not a dump of sampled model inputs. The Q4
rank bars follow the 8B M3-Focus evidence list (0003, 0005, 0004) in
`8b/rq1/predictions.jsonl`; they do not represent retrieval scores. The 142–156 s
annotation overlaps, but does not equal, the 120–150 s indexed clip. In the
paired example, check `guarded_ask` for `test_1_dough_location_clear` in each
model's `rq2/per_item.jsonl`. Only the 4B run skipped the follow-up.
