# PROJECT_CONTEXT

## C4 A+C visual evidence policies · 2026-12-14

See [development results](reports/AC_FOCUS.md) and [commands](docs/AC_FOCUS_RUN.md).
A keeps the 30 s manifest and uses real presentation timestamps in offline frame checks.
C adds optional M2-Frames, M2-Focus and M2-Dual selections; the last reuses the original
pre-rerank Top-3 as a sampling safeguard. M2-Budget is a separate length-based routing
ablation. The fixed visual answer experiment is pending valid SiliconFlow credentials.
No change to the B memory schema, original baselines, demo or test labels.
Only anonymous development fixtures and aggregate pilot outputs belong in results/ac_focus.

## Jake temporal retrieval ablations · 2026-12-12

[Results, limitations and reproduction](reports/EGOLIFEQA_EVENTS.md)

The event_window extension adds a search bound derived from the public upstream prompt,
relative day and period preferences, and a penalty for repeated views on habit/count queries.
Native and paper3 are unchanged. Both DeepSeek-V3.2 choice orders were run on exactly the same
three clips per question. Accuracy increased from 269/500 to 276/500 (paired p=0.265).
Strict hit counts rose from 113 to 125, with joint correctness and hit counts rising from 88 to 97.
The hard window excludes all available annotated points on four questions. event_soft retains
these points before day selection but reaches 123 strict hits. Within the selected hours, 343
questions still contain at least one annotated point. Only 125 survive Top-3 selection.
The GPU path accepts results/egolifeqa/jake_events/event_window as a frozen retrieval-only input.
These results use the public caption bank and have no bearing on the untouched course test split.

## EgoGPT video QA and fixed Top-3 · 2026-12-12

[Runbook](docs/EGOGPT_VIDEO_QA.md) · [Retrieval and media traces](results/egolifeqa/videoqa_smoke)

The paper3 policy shares upstream rewrite prompts, RagAgent.get_range and Chroma.custom_query.
It keeps three clips even for last-time questions, while native keeps upstream query behavior.
A three-query English transcript smoke run used Qwen on SiliconFlow and local OpenCLIP.
All nine selected Jake MP4s were verified against their LFS digests and decoded at about 1 FPS.
The full 500-question mix output is also usable as frozen input (980 distinct clips, 1,500 reads).
The new GPU stage binds RagAgent.extract_evidence in video mode and RagAgent.get_answer
to a local checkpoint. Captions and video controls share the same fallback prompt.
Run both modes on a fixed trace and score them with --paired-modes on the trusted host.
No CUDA generation accuracy is available yet. The Linux solver passed, with a separate Torch 2.1.2
environment. Never mix these preflight traces into the published 500-question experiment.

## EgoLifeQA · A1_JAKE · 2026-12-12

[500-question analysis](reports/EGOLIFEQA_JAKE.md) · [Setup, offline replay and GPU steps](docs/EGOLIFEQA_JAKE_RUN.md)

This benchmark is separate from the course development and test splits. The pinned Jake inventory
spans seven days and yields 6,263 clip intervals. The public query file excludes gold answers,
target times, annotated keywords and question categories. Only offline scoring reads those labels.
The search adapter restricts upstream Chroma to completed clips before scoring. End-aligned
captions and the diary prefix prevent future text from entering short, hourly or daily context.

The public-caption experiments use RagAgent.get_answer with direct captions or an empty evidence
dictionary. The agent policy calls upstream get_range for date and hour selection. The mix policy
is a local Chinese BGE extension combining sentence and clip vectors. With DeepSeek-V3.2 it scores
269/500 vs 157/500 without evidence, with strict Top-3 target coverage on 113 questions.
The native policy uses RagAgent.query, OpenCLIP, and the upstream last-time branch. A separate
GPU pipeline builds a model-only bank from raw media. Its full EgoGPT run is pending. Keep model
outputs and public captions separate. Do not infer paper-equivalent results from public captions.

## M2-Official · 2026-12-12

[Dev findings and figures](reports/M2_OFFICIAL_DEV.md) · [Local and GPU instructions](docs/M2_OFFICIAL_RUN.md)

The optional bridge loads EgoLife revision `7a97157908757cc898c26835b718653055ecc5f5`.
It calls upstream RagAgent and Chroma in isolated per-video, per-cutoff stores.
The upstream sentence Top-3 and the paper-aligned distinct clip Top-3 are separate rows.
SiliconFlow Qwen and DeepSeek share routing. The GPU EgoGPT caption path is unverified
on CUDA. The local runs used the existing v3 captions. No test questions were evaluated.
The best exploratory dev score was 15/20, falling to 12/20 after permuting choices.
The v3 reference still has the most jointly correct and temporally matched predictions.
Keep the original v3 pipeline for paired comparisons.

## Current A+C architecture

This repository implements the course C4 A+C scope around EgoLife/EgoButler:

- M0: current frame only.
- M1: 64 uniformly sampled historical frames.
- M2: paper-style day → hour → Top-3 native 30-second clip retrieval.
- M2+: M2 plus B-provided object/event/state fusion, with a temporal-diversity
  fallback when structured IDs are unavailable.

Qwen3-VL-8B-Instruct substitutes for the clip-captioning, per-clip evidence-card,
and answering roles of EgoGPT/GPT-4o. The repository does not claim to reproduce
the fine-tuned EgoGPT model.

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

Only 16 of 28 MP4 containers have an audio stream; 12 have no audio. On dev, only
`dev_3.mp4` has audio, so 32/41 clips are explicitly `no_audio`. Run ASR only for
clips with audio and inspect names, numbers and negation before claiming audio evidence.

## Verified SiliconFlow development results

All memory and answer calls use `Qwen/Qwen3-VL-8B-Instruct` through SiliconFlow.
The paper-style memory uses 30 representative frames per 30-second clip (about 1 FPS).
Captioning succeeded for 41/41 clips and answer generation had no API failures.

| Method | Answer accuracy | Evidence hit / Recall@3 | Temporal validity | Tokens/query |
|---|---:|---:|---:|---:|
| M0 | 40% | 0% | 100% | 571 |
| M1 (64 points; not Top-3 comparable) | 55% | 60% | 100% | 14,111 |
| M2 relation-aware paper pipeline | **60%** | 50% | 100% | 18,751 |

The videos have only one day/hour bucket each, so flat, hierarchical M2, and M2+
have the same Recall@3. Multi-hour or multi-day data is required to demonstrate
hierarchy pruning. The original-question sentence BM25 ablation reaches 55% Recall@3;
Qwen embedding and query rewriting reach 50% and do not improve retrieval on this
20-question dev set. M2's evidence-card stage improves answer grounding but currently
costs more tokens than M1 and should be compressed.

## Reproduction

```powershell
python scripts/audit_groundvqa_data.py --dev-json <dev.json> --test-json <test.json> --output-dir results/groundvqa/data_audit
python scripts/build_groundvqa_manifest.py --qa-json <dev.json> --split dev --output <manifest.jsonl> --representative-frames 30
python scripts/transcribe_groundvqa_audio.py --manifest <manifest.jsonl> --output-dir <transcripts>
python scripts/caption_groundvqa_memory.py --qa-json <dev.json> --manifest <manifest.jsonl> --transcript-dir <transcripts> --output-dir <memory_dir> --provider siliconflow --model Qwen/Qwen3-VL-8B-Instruct
python scripts/summarize_hierarchical_memory.py --memory-dir <memory_dir> --provider siliconflow --model Qwen/Qwen3-VL-8B-Instruct
python scripts/evaluate_groundvqa_ac.py --qa-json <dev.json> --memory-dir <memory_dir> --output-dir <eval_dir> --split dev --methods M2 --semantic-retrieval --query-rewriter qwen
python scripts/analyze_groundvqa_failures.py --predictions <eval_dir/predictions.jsonl> --output-dir <errors> --method M2
python -m pytest -q
```

Verified state: 30 tests pass. Detailed diagnosis is in
`reports/EgoLife论文方法复现与数据整改报告_2026-12-12.md`.
