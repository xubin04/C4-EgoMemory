# Privacy, Ethics & Data Governance Note

This repository implements **C4-EgoMemory**, an academic course project for **CSC5051 / CSC6052 / MDS5110 Natural Language Processing (Fall 2026, CUHK-Shenzhen)**, Track C4 (*"A visual personal assistant: it sees what you see, remembers it, and asks which one you mean"*).

## 1. Who Was Recorded & Dataset Provenance
- **Zero unconsented new recordings**: We did **not** record new third-party individuals or redistribute personal/private camera streams.
- **Public academic benchmarks only**:
  - **GroundVQA / QaEgo4D (`data_qaEgo4D/`)**: 28 egocentric video clips (`3` dev, `25` frozen test; `3.25` test hours) curated from [Ego4D](https://ego4d-data.org/) and [GroundVQA](https://github.com/hjr-1/GroundVQA), with public `query_time_sec` annotations (`150` test QA items, `28` paired ambiguity items).
  - **EgoLife (`EgoLifeQA A1_JAKE`)**: Used for complementary multi-day evaluation (`500` items over `7` days) under [EgoLife](https://arxiv.org/abs/2503.03803) public research data terms.
- All use complies strictly with upstream Ego4D and EgoLife research licenses. Raw videos (`*.mp4`) are stored in access-controlled Google Drive and local research storage—**never** committed to GitHub.

## 2. What Memory Artifacts Are Stored
- **Text-only episodic index**: The frozen Test-150 hierarchical memory bank (`results/groundvqa/test/8b/memory/clip_memory.jsonl`, `1,297,573 bytes` / `1.24 MB` across `398` 30-second clips) stores only third-person visual scene descriptions, object tags, structural state changes, and `[start_sec, end_sec]` timestamps.
- **Illustrations**: While `clip_memory.jsonl` stores text-only JSON, the figures display cropped, non-identifiable object and hand keyframes from public Ego4D clips.
- **Demo keyframes**: The demo uses the same cropped, non-identifiable hand and object views as the paper figures (`docs/assets/keyframes/*.jpg`).
- **UI walkthrough**: `docs/assets/egomemory_demo.mp4` is a self-contained rendering made strictly from cropped, non-identifiable hand and object keyframes and offline JSON metrics. It contains no raw video or audio.

## 3. Local-Only Inference & Browser Demo Privacy
- **Local open-weight evaluation**: All frozen benchmark evaluations (`Qwen3-VL-4B-Instruct`, `Qwen3-VL-8B-Instruct`, `Qwen3-VL-30B-A3B-Instruct`, `Gemma-3-12B-it`, and `Qwen3-Embedding-0.6B`) ran locally on an isolated research server (`vllm 0.35.0`) with zero external commercial API data retention.
- **Zero-upload browser playback (`docs/`)**: The static [GitHub Pages Demo](https://xubin04.github.io/C4-EgoMemory/) renders pre-computed JSON exports in the client browser. When users optionally load a local `.mp4` file for synchronized causal preview, playback uses `URL.createObjectURL` purely in browser memory—**no video bytes, queries, or cookies leave the user's machine**.

## 4. Release, Blurring & Deletion Policy
- Any public demonstration or future self-recorded egocentric capture must apply explicit participant consent and automated face/license-plate blurring prior to release.
- Because the memory bank is modular JSON keyed by `clip_id`, any time span (`[t_start, t_end]`) or source video can be scrubbed immediately upon deletion request without retaining residual video frames.
