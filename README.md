# C4-EgoMemory

**Live Demo & Video** · [GitHub Pages](https://xubin04.github.io/C4-EgoMemory/) · **Deliverables** · [A2 Poster PDF](deliverables/poster/C4_EgoMemory_Poster_A2.pdf) · [6-Page Report PDF](deliverables/report/main.pdf) · [Demo Video (MP4)](docs/assets/egomemory_demo.mp4) · **Privacy** · [PRIVACY.md](PRIVACY.md)

> **Research Question:** Behind a strict causal boundary (`clip.end <= query_time`, `frame.t <= query_time`), can episodic retrieval plus active-clip and recent-tail visual readout (`M3-Focus`) match or beat 64-frame prompting (`M1`) at a fraction of tokens and latency—and when should a visual assistant ask a clarifying question (`C2`) instead of guessing or always asking?

## Frozen Benchmark Results (`temporal_validity = 100%`)

### 1. GroundVQA Test-150 (25 videos, 3.25 h, 4 Open VLMs across 2 Families)

Memory bank indexed once with `Qwen/Qwen3-VL-8B-Instruct` (`398` 30s clips, `1.24 MB` JSON, `647,948 tok/h`; break-even vs. `M1`: **66.4 queries/h** for `M2-causal`, **99.7 queries/h** for `M3-Focus`).

| Model (Family) | Readout | Acc (n=150) | Mem R@3 | Evid Hit | Avg Frames | Tok / Q | Median Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-VL-4B` (Edge) | `M1` (64 uniform) | 46.00% | 96.00% | 96.0% | 64.0 | 12,469 | 8,349 ms |
| `Qwen3-VL-4B` (Edge) | `M3-Focus-nr` | 54.00% | 53.33% | 90.7% | 24.5 | **5,274** | **1,405 ms** |
| `Qwen3-VL-4B` (Edge) | **`M3-Focus`** | **55.33%** | **62.00%** | **94.7%** | 24.6 | 5,990 | 4,791 ms |
| `Qwen3-VL-8B` (Mid) | `M0` (current frame) | 45.33% | 6.00% | 6.0% | 1.0 | 336 | 465 ms |
| `Qwen3-VL-8B` (Mid) | `M1` (64 uniform) | 53.33% | 96.00% | 96.0% | 64.0 | 12,488 | 13,849 ms |
| `Qwen3-VL-8B` (Mid) | `M2-causal` | 55.33% | 43.33% | 70.7% | 11.2 | **2,729** | **1,696 ms** |
| `Qwen3-VL-8B` (Mid) | **`M3-Focus`** | **60.00%** | 59.33% | **94.0%** | 24.5 | 5,987 | 4,584 ms |
| `Qwen3-VL-30B-A3B` | `M1` (64 uniform) | 49.33% | 96.00% | 96.0% | 64.0 | 12,487 | 4,419 ms |
| `Qwen3-VL-30B-A3B` | **`M2-causal`** | **59.33%** | 43.33% | 70.7% | 11.2 | **2,735** | **855 ms** |
| `Gemma-3-12B-it` (Google) | `M1` (64 uniform) | 44.00% | 96.00% | 96.0% | 64.0 | 17,476 | 170,432 ms |
| `Gemma-3-12B-it` (Google) | `M2-causal` | 48.00% | 43.33% | 70.7% | 11.2 | **3,596** | **8,774 ms** |
| `Gemma-3-12B-it` (Google) | **`M3-Focus`** | **50.00%** | **60.00%** | **94.7%** | 24.4 | 7,909 | 26,101 ms |

- **Speed & Efficiency:** Across all 4 VLMs, the best memory readout reduces query tokens **`2.1x–4.6x`** and median latency **`1.7x–6.5x`** over `M1` (8B: `17` corrected vs. `7` regressed, net `+10`, `p = 0.0639 vs. M1`; 4B: `p = 0.0243`; 30B: `p = 0.0237`; Gemma-3-12B: `p = 0.1755 vs. M1`, `p = 0.0011 vs. M0`).
- **Guarded Clarification (`ambiguity_test.json`, `n=28`):** `C2` (`guarded_rewrite`) keeps **`57.1%–60.7%`** accuracy while cutting unnecessary follow-ups from `100%` (`always_append`) to **`7.1%–14.3%`**.
- **Counting & 7-Day Transfer:** Rapid event counting remains the main bottleneck (`33.3%–53.3%`, `n=15`, despite `100%` evidence coverage and `47%–60%` clip recall). On 7-day `EgoLifeQA Jake-500` captions (`DeepSeek-V3.2`), retrieval lifts QA accuracy from **`31.4%`** (no evidence) to **`55.2%`**.

## Environment & Reproduction

Tested with Python 3.12, `vllm 0.35.0`, `torch 2.14.0`, `transformers 5.25.1`, `Qwen/Qwen3-Embedding-0.6B`, and local OpenAI-compatible `vLLM` endpoints (`--provider local`).

```bash
# 0. Install & verify unit tests (22 passed, 1 skipped without GPU torch)
pip install -e ".[dev]"
python -m pytest tests -q
```

Download `data_qaEgo4D/` (25 test + 3 dev `.mp4` videos and JSON splits) from the [Google Drive dataset folder](https://drive.google.com/drive/folders/1qDjrVR6OmIt0hFpOwX9HNdNiGMwKWwpv) into the repo root, then run:

```bash
# 1. Build causal memory bank (398 native 30s clips across 25 Test-150 videos)
python scripts/build_memory.py manifest --qa-json data_qaEgo4D/test/groundvqa-c4-short-test-150.json --split test --video-root data_qaEgo4D/test --output results/groundvqa/test/8b/memory/clip_manifest.jsonl
python scripts/build_memory.py caption --qa-json data_qaEgo4D/test/groundvqa-c4-short-test-150.json --data-root data_qaEgo4D/test --manifest results/groundvqa/test/8b/memory/clip_manifest.jsonl --output-dir results/groundvqa/test/8b/memory --image-max-side 640 --provider local --model Qwen/Qwen3-VL-8B-Instruct --base-url http://127.0.0.1:8150/v1
python scripts/build_memory.py hierarchy --memory-dir results/groundvqa/test/8b/memory --provider local --model Qwen/Qwen3-VL-8B-Instruct --base-url http://127.0.0.1:8150/v1

# 2. Run Frozen Test-150 (RQ1) and Paired Ambiguity Test-28 (RQ2)
python scripts/evaluate.py groundvqa --qa-json data_qaEgo4D/test/groundvqa-c4-short-test-150.json --memory-dir results/groundvqa/test/8b/memory --output-dir results/groundvqa/test/8b/rq1 --methods M0 M1 M2-text M2 M2-causal M3-Focus-no-rerank M3-Focus --semantic-retrieval --emb-provider local --emb-model Qwen/Qwen3-Embedding-0.6B --emb-base-url http://127.0.0.1:8151/v1 --provider local --model Qwen/Qwen3-VL-8B-Instruct --base-url http://127.0.0.1:8150/v1
python scripts/run_clarify_and_count.py ambiguity-eval --qa-json data_qaEgo4D/test/ambiguity_test.json --video-root data_qaEgo4D/test --output-dir results/groundvqa/test/8b/rq2 --provider local --model Qwen/Qwen3-VL-8B-Instruct --base-url http://127.0.0.1:8150/v1

# 3. Recompute stats, regenerate quantitative charts & web demo export (CPU only)
python scripts/build_final_artifacts.py

# 4. Optional: rebuild editable PowerPoint evidence plates & poster PPTX
#    Requires: pip install python-pptx pypdf  +  Windows Microsoft PowerPoint (for COM PDF export)
python scripts/build_ppt_diagrams.py
python scripts/build_poster_pptx.py
```

## Repository Structure

```text
src/egomemory/   # Core causal video timeline, dataset loader, memory, BM25/dense/rerank retrieval, clarify guard, strategies
scripts/         # Memory builder, evaluator, clarify/count runner, PPT diagram & chart builders, Overleaf sync
tests/           # 7 offline verification suites (causality, retrieval, strategies, clarification, datasets, memory, EgoLife)
results/         # Frozen 4-VLM Test-150 & Test-28 runs, EgoLifeQA Jake-500 logs, generated figures & analysis JSON
deliverables/    # A2 Poster (TeX/PDF/PPTX), 6-page NeurIPS Report (TeX/PDF), 4-min Pitch, cropped Ego4D keyframes
docs/            # Static GitHub Pages interactive demo, walkthrough MP4, and downloadable deliverable PDFs
```

## Acknowledgments & Data Provenance

This project builds on open research for academic study (CSC5051 / CSC6052 / MDS5110 Fall 2026 Track C4, CUHK-Shenzhen; Team: Shaoyan Wang, Chen Wang, Bin Xu):
- **[EgoLife / EgoButler](https://arxiv.org/abs/2503.03803)** (CVPR 2025): 30s clip indexing, hierarchical memory (`clip -> hour -> day`), EgoRAG baseline, and `A1_JAKE` 7-day benchmark.
- **[Ego4D](https://ego4d-data.org/) & [GroundVQA](https://github.com/hjr-1/GroundVQA)**: Source egocentric clips and QA annotations behind `data_qaEgo4D/`. Use of videos must follow upstream Ego4D and EgoLife licenses.
