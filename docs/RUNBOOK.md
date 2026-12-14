# C4-EgoMemory Runbook

Unified guide for installing dependencies, running tests, building causal memory banks, evaluating GroundVQA & EgoLifeQA (`A1_JAKE`), and running visual clarification/counting pilots.

## 1. Environment Setup

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Optional extras in `pyproject.toml`:
- `pip install -e ".[official]"` — OpenCLIP / ChromaDB adapters for upstream EgoRAG baselines.
- `pip install -e ".[egogpt]"` — Transformers / Whisper dependencies for local EgoGPT captioning & GPU video QA.

Copy `.env.example` to `.env` (never commit `.env`) and set:

```bash
SILICONFLOW_API_KEY=your_key_here
```

Run the unit suite offline (no API key or video downloads needed):

```bash
python -m pytest -q
```

## 2. Core Data Contracts & Causality Rules

- **Strict anti-leakage boundary**: Retrieval and prompting only receive `PublicGroundVQAQuestion` (`question_id`, `video_id`, `query_time`, `question`, `choices`) or EgoLife `Query`. Ground-truth `answer`, `answer_letter`, and `temporal_windows` live in `GroundVQAGroundTruth` and are accessed solely by offline scorers.
- **Query-time causality**: Every memory lookup filters by `is_complete_before(clip_date, clip_end_time, query_date, query_time)` (or `eligible(clip, q)`), ensuring future clips and incomplete summaries never enter context.
- **Authoritative splits**:
  - Dev: `data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json`
  - Test: `data_qaEgo4D/test/groundvqa-c4-short-test-150.json`

## 3. Unified CLI Workflows

### A. Build Memory (`scripts/build_memory.py`)

```bash
# 1. Build source-boundary-preserving 30s clip manifest
python scripts/build_memory.py manifest --qa-json data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json --output out/manifest.jsonl --representative-frames 30

# 2. Caption clips with Qwen3-VL via SiliconFlow (cached)
python scripts/build_memory.py caption --qa-json data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json --manifest out/manifest.jsonl --output-dir out/memory

# 3. Build extractive or Qwen hour/day summaries
python scripts/build_memory.py hierarchy --manifest out/manifest.jsonl --output-dir out/memory
python scripts/build_memory.py hierarchy --memory-dir out/memory

# 4. Prepare EgoLifeQA (A1_JAKE) public queries & SRT clip bank
python scripts/build_memory.py egolife-prepare --root .official-cache/jake --build-diary
```

### B. Evaluate (`scripts/evaluate.py`)

```bash
# GroundVQA M0 / M1 / M2 / M2+
python scripts/evaluate.py groundvqa --qa-json data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json --memory-dir out/memory --output-dir out/eval --methods M0 M1 M2 M2+

# AC Focus visual readout coverage check (offline, uses decoded timestamps)
python scripts/evaluate.py focus data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json --routes results/ac_focus/routes.json --out out/focus

# Offline scorer for EgoLifeQA A1_JAKE runs
python scripts/evaluate.py egolife --root .official-cache/jake out/egolife/mix_deepseek

# Data audit (no VLM calls)
python scripts/evaluate.py audit --dev-json data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json --test-json data_qaEgo4D/test/groundvqa-c4-short-test-150.json --output-dir out/audit
```

### C. Visual Clarification & Counting Pilot (`scripts/run_clarify_and_count.py`)

```bash
python scripts/run_clarify_and_count.py prepare --dev-json data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json
python scripts/run_clarify_and_count.py clarify <archive.zip> <dev_videos_dir> out/pilot
python scripts/run_clarify_and_count.py count <archive.zip> <dev_videos_dir> out/pilot
python scripts/run_clarify_and_count.py score <archive.zip> <dev_videos_dir> out/pilot out/pilot_scores
```

### D. Plot Summary Figures (`scripts/plot_results.py`)

```bash
python scripts/plot_results.py audit
python scripts/plot_results.py focus
python scripts/plot_results.py groundvqa
python scripts/plot_results.py egolife
```

## 4. Web Demo (`docs/`)

The static GitHub Pages showcase lives in [`index.html`](index.html), [`app.js`](app.js), [`styles.css`](styles.css), [`demo_data.js`](demo_data.js), [`groundvqa_data.js`](groundvqa_data.js), and `assets/`. Keep all showcase files independent of Python packaging so GitHub Pages continues serving cleanly at <https://xubin04.github.io/C4-EgoMemory/>.
