# PROJECT_CONTEXT

## Current A+C architecture

This repository implements the course C4 A+C scope around EgoLife/EgoButler:

- M0: current frame only.
- M1: 64 uniformly sampled historical frames.
- M2: paper-style day → hour → Top-3 native 30-second clip retrieval.
- M2+: M2 plus B-provided object/event/state fusion, with a temporal-diversity
  fallback when structured IDs are unavailable.

Qwen3-VL-8B-Instruct substitutes for the clip-captioning and answering roles of
EgoGPT. The repository does not claim to reproduce the fine-tuned EgoGPT model.

## Authoritative GroundVQA data

Use only:

- `data/qaego4d/dev/groundvqa-c4-short-dev-20.json`: 3 videos, 20 questions,
  0.3355 hours, 41 native clips.
- `data/qaego4d/test/groundvqa-c4-short-test-150.json`: despite the filename,
  25 videos and 149 questions, 3.2526 hours, 392 native clips.

The root-level 150-question JSON is stale. The final data file intentionally omits
the extra `Where is the plate?` question.

All public retrieval inputs are represented by `PublicGroundVQAQuestion`; answers
and temporal windows live in a separate `GroundVQAGroundTruth` object. No query code
may inspect labels. Because `query_time_sec` is absent, the loader uses video end as
the public query-time cutoff and records this limitation in the audit report.

## B interface

C reads the stable files `clip_memory.jsonl`, `hour_summaries.jsonl`, and
`day_summaries.jsonl`. Clip records preserve source paths, timestamps, frame IDs,
visual captions, original transcripts, structured memory, object IDs, event IDs and
state changes. Relative-time sidecar SRT files are supported; for `dev_1.mp4`, provide
`dev_1.srt` under `--transcript-dir`.

All 28 MP4 containers have an audio stream, but the supplied data has no transcripts.
Run ASR and inspect names, numbers and negation before claiming visual-audio memory.

## Verified development results

| Configuration | Method | Evidence hit / Recall@3 | Temporal validity |
|---|---|---:|---:|
| 8 frames | M0 | 0% | 100% |
| 8 frames | M1 (64 points; not Top-3 comparable) | 60% | 100% |
| 8 frames | M2 flat | 45% | 100% |
| 8 frames | M2 | 45% | 100% |
| 8 frames | M2+ | 50% | 100% |
| 16 frames | M2 flat | 45% | 100% |
| 16 frames | M2 | 45% | 100% |
| 16 frames | M2+ | **55%** | 100% |

The videos have only one day/hour bucket each, so flat and hierarchical M2 have the
same pool. Multi-hour or multi-day data is required to demonstrate hierarchy pruning.
Qwen re-querying scored 40%, below the 45% deterministic query, so it is an optional
ablation rather than the default.

Complete answer accuracy is pending provider budget. The only successful subset was
8-frame M2: 9/20 API calls succeeded and 4/9 were correct. Do not report the 20%
failure-counted run as final model accuracy.

## Reproduction

```powershell
python scripts/audit_groundvqa_data.py --dev-json <dev.json> --test-json <test.json> --output-dir results/groundvqa/data_audit
python scripts/build_groundvqa_manifest.py --qa-json <dev.json> --split dev --output <manifest.jsonl>
python scripts/caption_groundvqa_memory.py --qa-json <dev.json> --manifest <manifest.jsonl> --output-dir <memory_dir> --provider openrouter --model qwen/qwen3-vl-8b-instruct
python scripts/summarize_hierarchical_memory.py --memory-dir <memory_dir> --provider openrouter --model qwen/qwen3-vl-8b-instruct
python scripts/evaluate_groundvqa_ac.py --qa-json <dev.json> --memory-dir <memory_dir> --output-dir <eval_dir> --split dev --methods M0,M1,M2_flat,M2,M2+
python -m pytest -q
```

Verified state: 28 tests pass. Detailed diagnosis is in
`reports/GroundVQA_新增数据AC评估与数据改进报告.md`.
