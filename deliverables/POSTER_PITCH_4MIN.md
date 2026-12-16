# EgoMemory · 4-Minute Poster Presentation & Q&A Playbook

**Course:** CSC5051 / CSC6052 / MDS5110 Natural Language Processing · Track C4  
**Team:** Shaoyan Wang, Chen Wang, Bin Xu (School of Data Science, CUHK-Shenzhen)  
**Key Deadlines (Asia/Shanghai):**
- **Dec 17, 17:00:** Poster PDF due for teaching-team printing (`deliverables/poster/C4_EgoMemory_Poster_A2.pdf`)
- **Dec 18:** In-person Poster Presentation (4 minutes per team, rated by TAs & peers)
- **Dec 25, 23:59:** Final 6-Page Report + Reproducibility Submission (`deliverables/report/main.pdf`)

> [!IMPORTANT]
> **Pre-Submission Check Before Dec 17 17:00 Upload:**  
> Replace `[Shaoyan Wang ID]` and `[Chen Wang ID]` in [`deliverables/poster/poster.tex`](poster/poster.tex), [`deliverables/poster/C4_EgoMemory_Poster_A2.pptx`](poster/C4_EgoMemory_Poster_A2.pptx), and [`deliverables/report/main.tex`](report/main.tex) before exporting the final print PDF and Overleaf upload!

---

## 1. Timed 4-Minute Pitch Script (Point Along the Asymmetric Poster)

### 0:00 – 0:40 | Hook & Causal Problem *(Point to Tier 1 Top-Left: Method Diagram & Keyframes)*
- **Opening Hook:** "Imagine asking smart glasses: *'What did I put in the dough?'* Earlier you mixed dough with sugar; right now you are spreading tomato sauce. When a 64-frame uniform baseline (`M1`) looks at the whole past, those frames *contain* the answer window—yet the early mixer distracts `Qwen3-VL-8B` into answering **sugar** instead of **sauce**."
- **Causal Rule:** "To test this honestly in an online stream, we enforce a strict causal invariant at query time $t$: captions from 30-second clips are only searchable once finished ($c.\mathrm{end} \le t$), while raw frames remain visible up to $t$ ($\tau \le t$), including the ongoing clip prefix."

### 0:40 – 1:40 | Architecture & Multi-Model Gains *(Point to Tier 1 KPI Rail → Tier 2 Left Pareto + Table)*
- **How `M3-Focus` Works:** "`Qwen3-VL-8B` indexes each finished 30s clip once from 16 frames. At query time, hybrid BM25 + `Qwen3-Embedding-0.6B` RRF plus listwise reranking picks Top-3 clips, fused with global context and the last 35s—averaging **< 25 frames per query**."
- **4-Model / 2-Family Evidence (`GroundVQA Test-150`, zero leakage; `1.7×–6.5×` lower median latency, `2.1×–4.6×` fewer tokens overall):**
  - "`Qwen3-VL-8B`: **`60.00%`** vs `53.33%` `M1` (`94.0%` hit rate), shifting 17 `M1` errors right against 7 regressions (net `+10`) while cutting tokens **$2.1\times$** and latency **$3.0\times$**."
  - "`Qwen3-VL-4B` (Edge): **`55.33%`** vs `46.00%` `M1` ($p=0.0243$, `1.7×` faster)—beating 8B `M1` at under half the tokens."
  - "`Qwen3-VL-30B-A3B` (MoE): peaks at **`59.33%`** with lightweight `M2-causal` ($p=0.0237$, **$4.6\times$** fewer tokens, `855 ms`)."
  - "`Gemma-3-12B-it` (Google): **`50.00%`** vs `44.00%` `M1`, cutting median latency **$6.5\times$** (`26.1 s` vs `170.4 s`)."
- **Amortization:** "One-time indexing breaks even after **`99.7` queries/video-hour** (`13.0` queries on an 8-min clip)."

### 1:40 – 2:35 | When to Ask a Follow-up *(Point to Tier 2 Right Plot → Tier 3 Case (b) & Live QR)*
- **Paired Test (`Ambiguity Test-28`, 14 matched pairs):** "Suppose there are two kneaded doughs—a long piece on the board and a round piece on the counter. Asking unconditionally (*Always*) disrupts every clear request and actually **drops 8B accuracy** from `57.14%` to `50.00%` because noisy rewrites distract it."
- **Lexical Guard (`C2`):** "Our `C2` guard suppresses clarification whenever lexical scope cues (timestamps, colors, ordinals) already disambiguate, and verifies intent preservation after rewriting—cutting extra asks from `100%` to **`7.1%–14.3%`** while holding `57.1%–60.7%` accuracy. On the paired dough example, `4B` skips both requests whereas `8B` asks on both, illustrating the precision–coverage trade-off."
- **Live Demo Pointer:** "You can scrub the causal wall live, toggle `C0/C1/C2`, or watch our 70s walkthrough via the **Live Demo & Video QR code**."

### 2:35 – 3:25 | Honest Limitations & Extended Scope *(Point to Tier 3 Case (c) & Bottom-Right Boundaries)*
- **Counting Failure Mode:** "We isolated one clear structural failure: across all four VLMs, focused retrieval achieves **`100%` evidence coverage** (`47%–60%` retrieved-clip hits) on counting intervals ($n=15$), yet counting accuracy is only **`33.3%–53.3%`**—for example, seeing discrete frames from 3 rapid wire pickups in 3 seconds leads `8B` to count two instead of three."
- **Week-Long QA Complement:** "On pre-extracted captions from 7-day `EgoLifeQA Jake-500`, QA accuracy reaches `55.2%` vs `31.4%` without evidence."

### 3:25 – 4:00 | Closing *(Invite Questions)*
- "In short: respecting strict clip causality and replacing dense 64-frame sampling with focused retrieval + guarded clarification yields higher accuracy, $2.1\times$–$4.6\times$ fewer tokens, and far fewer redundant interruptions across two model families—and cleanly surfaces discrete-frame counting as the next bottleneck. Happy to take questions."

---

## 2. High-Probability TA & Peer Q&A Reference

| Likely Question | Grounded Answer |
| :--- | :--- |
| **"Why does 64-frame `M1` have `96%` coverage yet lower accuracy than `M3-Focus`?"** | Seeing a frame inside 64 uniform frames crowds visual attention with earlier distractors (`8B` answers *sugar* instead of *sauce* in `test_1 Q4`). `M3-Focus` achieves `17` corrected vs `7` regressed (net `+10`; `p=0.0639` vs `M1`, `p=0.0026` vs `M0`, `p=0.0013` vs `M2-text`). |
| **"Why didn't `30B-A3B` peak with `M3-Focus` like `4B/8B/Gemma`?"** | With 11.2 targeted frames (`M2-causal`), the stronger MoE model already resolves the answer cleanly (`59.33%`, `855 ms`), whereas adding global/recent tail + listwise reranking (`24.34` frames) slightly dilutes focus (`56.67%`). |
| **"Isn't building the clip index expensive for short clips?"** | Index construction takes `647,948` tokens/video-hour (`~84,302` tokens for an average 7.8-min test clip). It breaks even against 64-frame `M1` at `66.4` queries/h (`M2-causal`) and `99.7` queries/h (`M3-Focus`), or `8.6` / `13.0` queries on an 8-min clip—so offline indexing pays off for repeated queries, while `M2-causal` handles short sessions best. |
| **"Doesn't `4B C2` miss `85.71%` of ambiguous requests?"** | Yes—we report that trade-off openly. `4B` keeps unnecessary interruptions down to `7.14%` (`1/14`) and rises to `60.71%`, at the cost of missing `12/14` ambiguous cues; stronger models (`8B/30B/Gemma-12B`) catch `12/14` ambiguous items (`14.29%` missed) at `14.29%` extra asks, while `C2+` (`Grounded`) reaches `0.00%` extra asks on `8B/30B` at higher miss rates. |
| **"Why do all models fail counting despite `100%` evidence hit rate?"** | Static sparse frame sampling (`< 25` frames total, ~1–2s spacing) confirms an event happened but misses rapid repeated actions inside short intervals (`33.3%–53.3%` across all 4 models on `n=15`). Dense local bursts or action-boundary detectors are needed for counting. |
| **"Did you collect private video or call external commercial APIs on videos?"** | No. All `Test-150` / `Test-28` experiments use public academic benchmarks (`Ego4D`/`GroundVQA`) evaluated locally with open weights via `vLLM`, stored as text-only logs (`clip_memory.jsonl`); the web demo runs local preview playback purely in browser memory (`URL.createObjectURL`), and figures show only cropped hand/object views. |
