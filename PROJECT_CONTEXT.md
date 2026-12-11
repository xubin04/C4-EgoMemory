# PROJECT_CONTEXT

## Current architecture

This repository implements the course A+C scope for EgoMemory while keeping the
existing B pilot intact.

- M0: current frame only.
- M1: 64 uniformly sampled historical frames.
- M2: EgoLife-style day -> hour -> Top-3 native 30-second clip retrieval.
- M2+: M2 plus event/object/state-aware fusion for first/last/count style queries.

Qwen/Qwen3-VL-8B-Instruct is used as an **EgoGPT-style substitute** for 30-second
visual-audio captions and as the fixed final answerer. The project does not claim to
reproduce the fine-tuned EgoGPT model.

## Data contracts

`results/egorag/clip_manifest.jsonl` contains 137 source-boundary-preserving clips.
The production memory bank is under `results/egorag/memory_qwen/`:

- `clip_memory.jsonl`: Qwen caption + original transcripts + structured memory +
  source video/timestamps/frame IDs.
- `hour_summaries.jsonl`: two Qwen map-reduce hour summaries.
- `day_summaries.jsonl`: one Qwen map-reduce day summary.

All retrieval is date-aware and filters evidence before scoring. Query code receives a
sanitized public question object and cannot access `answer`, `target_time`, `reason`, or
hidden keyword labels.

## Reproduction

```powershell
python scripts/build_clip_manifest.py
python scripts/caption_clip_memory.py --output-dir results/egorag/memory_qwen --workers 3
python scripts/summarize_hierarchical_memory.py
python scripts/evaluate_egorag_ac.py --memory-dir results/egorag/memory_qwen
python -m pytest -q
```

API successes are cached; error records are diagnostic and retried. Final verified
state: 137/137 clips captioned, 2 hour summaries, 1 day summary, 19 tests passing.

## Final pilot results (10 questions)

| Method | Answer accuracy | Evidence recall | Temporal validity | End-to-end latency | Tokens/query |
|---|---:|---:|---:|---:|---:|
| M0 | 10% | 0% | 100% | 2.87 s | 598 |
| M1 | 40% | 50% | 100% | 19.80 s | 19,551 |
| M2 flat ablation | 40% | 60% | 100% | 5.42 s | 9,427 |
| M2 EgoRAG | 40% | 60% | 100% | 5.44 s | 9,427 |
| M2+ | 30% | 70% | 100% | 10.86 s | 9,920 |

This one-day, 1.138-hour subset contains only two hour buckets, so flat and
hierarchical retrieval select the same candidate pool. It cannot demonstrate the
scalability benefit of day/hour narrowing; multi-day data is required for that claim.

Detailed diagnosis: `reports/AC_EgoLife重构完整结果说明.md`.

