# C4-EgoMemory

Minimal, causal egocentric video memory & hierarchical EgoRAG toolkit (`M0` / `M1` / `M2` / `M2+` / `AC Focus` / `EgoLifeQA`).

**[Interactive GitHub Pages Demo](https://xubin04.github.io/C4-EgoMemory/)** · **[Runbook](docs/RUNBOOK.md)** · **[Evaluation Summary](reports/EVALUATION_SUMMARY.md)** · **[Data Audit](reports/DATA_AUDIT.md)**

---

## Structure

```text
C4-EgoMemory/
├── src/egomemory/           # 10 cohesive library modules
│   ├── __init__.py          # Core public exports
│   ├── video.py             # Clock utils, VideoTimeline, 30s source-boundary manifests
│   ├── memory.py            # SRT cues, entity/event association, HierarchicalMemoryBank, Qwen summarizer
│   ├── datasets.py          # Anti-leakage GroundVQA & EgoLifeQA loaders
│   ├── vlm.py               # VisionLanguageClient, EgoRAGQueryRewriter, EvidenceCards, QwenACAnswerer
│   ├── retrieval.py         # BM25Retriever, SemanticEmbeddingClient, HierarchicalEgoRAG
│   ├── clarify.py           # Ambiguity detection, guarded follow-up rewriting, event counting
│   ├── strategies.py        # M0, M1, M2, M2-EgoRAG, and AC Focus visual readouts
│   ├── service.py           # Unified ACService interface
│   └── egolife.py           # EgoLife (A1_JAKE) retrieval, temporal event routing, VideoQA & scoring
├── scripts/                 # 4 unified CLIs
│   ├── build_memory.py      # manifest | caption | hierarchy | egolife-prepare
│   ├── evaluate.py          # groundvqa | focus | egolife | audit
│   ├── run_clarify_and_count.py  # prepare | clarify | count | score
│   └── plot_results.py      # audit | focus | groundvqa | egolife
├── tests/                   # 6 comprehensive pytest suites
├── results/                 # Curated benchmark CSVs, JSONs, and figures
├── reports/                 # EVALUATION_SUMMARY.md & DATA_AUDIT.md
└── docs/                    # Live GitHub Pages demo (index.html, app.js, assets/) + RUNBOOK.md
```

---

## Quickstart

```bash
pip install -e ".[dev]"
python -m pytest -q
```

Set `SILICONFLOW_API_KEY` (see `.env.example`) for online VLM/LLM runs:

```bash
# Build causal memory hierarchy & evaluate on GroundVQA dev
python scripts/build_memory.py manifest --qa-json data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json --output out/manifest.jsonl
python scripts/evaluate.py groundvqa --qa-json data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json --output-dir out/eval --methods M0 M1

# Validate AC Focus frame coverage offline
python scripts/evaluate.py focus data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json
```

See [docs/RUNBOOK.md](docs/RUNBOOK.md) for full CLI options, optional extras (`official`, `egogpt`), and EgoLifeQA reproduction.

---

## Headline Results (Verified from `results/`)

### GroundVQA Dev (`n = 20`, causal cutoff enforced)

| Policy | Accuracy | Target Hit / Recall@3 | Tokens / Query | Source |
|---|---:|---:|---:|---|
| `M0` (current frame) | 40.0% | 0.0% | 570.6 | [experiment_summary.csv](results/groundvqa/dev/paper_method_v3/evaluation/summary/experiment_summary.csv) |
| `M1` (64 uniform frames) | 55.0% | 60.0% | 14,110.9 | [experiment_summary.csv](results/groundvqa/dev/paper_method_v3/evaluation/summary/experiment_summary.csv) |
| `M2` (hierarchical EgoRAG) | 60.0% | 50.0% | 18,751.2 | [experiment_summary.csv](results/groundvqa/dev/paper_method_v3/evaluation/summary/experiment_summary.csv) |
| `M2-Budget` (AC Focus cached) | **80.0% (16/20)** | — | **5,444.1** | [cached_scores.csv](results/ac_focus/cached_scores.csv) |
| `M2-Dual` (decoded frame hit) | — | **100% (20/20)** | — | [coverage.csv](results/ac_focus/coverage.csv) |

### Ambiguity Clarification Pilot (`n = 10` paired dev inputs)

| Method | Total Correct (`/10`) | Ambiguous Solved (`/5`) | Unnecessary Follow-ups (`/5`) | Source |
|---|---:|---:|---:|---|
| `guess` (direct M1) | 8 | 3 | 0 | [dialog_summary.csv](results/ac_focus/dialog_summary.csv) |
| `always_append` | 8 | 3 | 5 | [dialog_summary.csv](results/ac_focus/dialog_summary.csv) |
| `guarded_rewrite` | **10** | **5** | **0** | [dialog_summary.csv](results/ac_focus/dialog_summary.csv) |

### EgoLifeQA (`A1_JAKE`, `n = 500`, 7-day timeline)

| Run | Accuracy | Strict Top-3 Hits | Avg Tokens | Source |
|---|---:|---:|---:|---|
| `prior_deepseek` (no evidence) | 31.4% (157/500) | 0 | 444.9 | [summary.csv](results/egolifeqa/jake/comparison/summary.csv) |
| `agent_qwen` (upstream agent) | 43.8% (219/500) | 84 | 6,541.5 | [summary.csv](results/egolifeqa/jake/comparison/summary.csv) |
| `mix_deepseek` (cue + clip BGE) | **53.8%** (269/500) | 113 | **975.4** | [summary.csv](results/egolifeqa/jake/comparison/summary.csv) |
| `event_window` (temporal routing) | — | **125** (`+2.40 pp`, `p = 0.000488`) | — | [stages.csv](results/egolifeqa/jake_events/comparison/stages.csv) |
