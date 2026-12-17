# Rebuilding the EgoMemory figures

Run from the repository root with LibreOffice (set `SOFFICE` if not on PATH)
or Windows PowerPoint as a fallback. Use Python 3.12 with
python-pptx, Pillow, pypdf, matplotlib, NumPy, PyMuPDF and qrcode. Put the TeX Live
executables and `pdftoppm` on PATH. The presentation scripts and analysis script can use separate
environments. No video decoder or raw footage is required.

1. `python scripts/build_ppt_diagrams.py` creates the editable 16:9 plates and uses
   the available exporter to produce two PDFs and their PNGs in this folder and
   `results/groundvqa/test/figures/`.
2. `python scripts/build_final_artifacts.py` rebuilds the charts from frozen results,
   verifying the recomputed analysis against `analysis_summary.json` without
   overwriting it. Dev bars use the two Dev prediction logs. The script syncs eight
   PDF/PNG pairs to the report, four to the poster and eight PNGs to `docs/assets/`.
3. In `deliverables/poster/`, run `pdflatex -jobname=C4_EgoMemory_Poster_A2 poster.tex`
   twice. Keep the included QR images in `figures/`.
4. Back at the root, run `python scripts/build_poster_pptx.py`. It reads the poster's
   layout commands and values, checks the table against `analysis_summary.json`,
   and uses the shared logo and QR images. It embeds the four plots at
   print resolution. Edit the plates in the separate two-slide deck. If changing
   a QR target, repeat steps 3 and 4 so both versions use the updated code.
5. In `deliverables/report/`, run `pdflatex main.tex`, `bibtex main`, and
   `pdflatex main.tex` twice. Check pagination and inspect the final PDFs.
6. Sync the report and poster PDFs to `docs/assets/C4_EgoMemory_Report.pdf` and
   `docs/assets/C4_EgoMemory_Poster_A2.pdf`. Rebuild the narrated walkthrough with
   `.venv\Scripts\python.exe scripts\build_demo_video.py` on Windows. This requires
   Microsoft Edge, Playwright, edge-tts, NumPy and imageio-ffmpeg. Only the English
   narration text is sent to the speech service. The HTML stage, frame rendering
   and audio mix run locally. The build writes the MP4 and poster to `docs/assets/`
   and records rounded and exact chapter starts in `video_chapters.json` here.

The two Q4 strips are illustrative hand/object crops of `test_1.mp4`, not logs
of model inputs. The muted strip uses seconds 0, 9, 18, 30, 35, 42, 67, 77, 82,
88, 93, 98, 104, 110, 135, 145, 155 and 163. The focused strip uses 35, 82,
143, 146, 150 and 172. The Q4 costs, frame counts and rank of the sauce clip
come from the 8B M3-Focus and M1 rows in `8b/rq1/predictions.jsonl`. The 142–156 s
annotation overlaps, but does not equal, the 120–150 s indexed clip. In the
paired example, check `guarded_ask` for `test_1_dough_location_clear` in each
model's `rq2/per_item.jsonl`. Only the 4B run skipped the follow-up.
