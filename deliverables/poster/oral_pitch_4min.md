# EgoMemory · 4-Minute Oral Poster Pitch Script (Dec 18)

**Goal:** Deliver a crisp, energetic 4-minute pitch covering **Research Question -> Baseline -> Main Result -> Honest Limitation + Live Demo**.

---

### [0:00 – 0:45] The Hook & Research Question
> "Hi everyone, we are presenting **C4-EgoMemory**, a strictly causal episodic memory and active clarification assistant for first-person wearable video.
>
> Suppose you are wearing smart glasses and ask: *'What did I put in the dough?'* or *'Where did I put it?'*
> A naive assistant tries one of two shortcuts: either re-encoding 64 frames from your history on every single question—which is slow and burns over 12,000 tokens per query—or asking *'Which one do you mean?'* on every prompt, even when the user already specified it clearly.
>
> So we study two concrete questions across **four open VLMs from two distinct model families**: `Qwen3-VL` (**4B, 8B, and 30B-A3B**) and cross-family **Google `Gemma-3-12B-it`**:
> 1. Can a **strictly causal text-and-frame memory** beat 64-frame long-context prompting at much lower query cost?
> 2. Can a **guarded clarification trigger** decide when to ask vs.\ answer directly without annoying the user?"

---

### [0:45 – 1:45] Method: Strict Causality + `M3-Focus` + Guarded `C2`
*(Point to Block 1 & the TikZ pipeline in Block 2)*
> "Our first rule is **strict causality**: at query time $t$, only clips ending before $t$ ($\text{clip.end} \le t$) are eligible, and any active-clip frames are floored to milliseconds $\lfloor t \rfloor_{\text{ms}}$. Across all 25 frozen test runs, temporal validity is **100%** with zero future leakage.
>
> Why did standard `M2` underperform on short videos? First, if the answer happened in the **currently unfolding 30-second clip**, completed-clip memory missed it. **M2-causal** adds sparse sampling from that active clip.
> Second, **M3-Focus** caps visual input at **at most 25 frames**: 6 sparse global context frames, 5 frames each for Top-3 retrieved clips from hybrid BM25 + `Qwen3-Embedding-0.6B` RRF + listwise reranking, plus 7 frames from the recent 35-second tail.
>
> For ambiguous queries (`RQ2`), our **guarded `C2` trigger** suppresses follow-ups whenever lexical scope cues (timestamps, colors, ordinal words like *first/last*) or visual grounding (`C2+`) already disambiguate the target, and enforces intent preservation during query rewriting."

---

### [1:45 – 3:00] Main Frozen Test-150 & `ambiguity_test` 28 Results
*(Point to Table 3 & Pareto Figure 5)*
> "Everything was designed on a 20-question dev split and frozen before touching the unseen **150-question Test set** and **28 paired ambiguity queries**.
> - On **Qwen3-VL-8B**, **M3-Focus reaches 60.0% (90/150)** vs.\ **53.3%** for 64-frame M1—a **+6.7 point gain** with **2.1x fewer tokens** and **3.0x lower median latency** (`4.58s` vs `13.85s`). Our retrieval-and-correct count nearly doubles from 35 to 62, with 94% evidence hit rate.
> - On **Qwen3-VL-30B-A3B**, **M2-causal hits 59.3%** vs.\ **49.3%** M1 (`p = 0.024`) with **4.6x fewer tokens** (`0.86s` latency).
> - On **4B Edge**, **M3-Focus (+rerank)** jumps to **55.3%** (significantly beating 4B M1's 46.0%, `p = 0.024`) and surpasses 8B M1, while **M3-Focus-nr** hits **54.0%** at **`1.41s`** median latency!
> - Crucially, this **generalizes across model families**: on **Google Gemma-3-12B-it**, `M3-Focus` reaches **50.0%** vs.\ **44.0%** for 64-frame M1 (+6.0 pts; `p = 0.0011` vs.\ M0) while cutting tokens **2.2x** (`7,909` vs `17,476`) and slashing median latency **6.5x** (`26.1s` vs `170.4s`).
>
> Looking at amortized cost *(point to Block 6)*: indexing costs 648k tokens per video-hour once, breaking even with M1 at **66 queries/hour** for `M2-causal` and **100 queries/hour** for `M3-Focus`.
>
> On **RQ2** *(point to Block 7)*: blindly asking on every query (`always_append`) triggers **100% unnecessary questions** on clear prompts and *drops* 8B accuracy from **57.1% to 50.0%**. `guarded_rewrite` keeps accuracy at **57.1%–60.7%** across all four models (lifting Gemma-3 from `53.6%` to `57.1%`) while slashing unnecessary asks to **7.1%–14.3%**."

---

### [3:00 – 3:30] Honest Failure & Limitation
*(Point to Block 4)*
> "Here is an honest look at where the system succeeds and fails:
> - On Test Q4 (*'What did I put in the dough?'*), 64-frame M1 gets distracted by earlier mixer frames and answers *sugar*. `M3-Focus` hits `clip_0005` (*tomato sauce*) and answers right.
> - However, **counting is our clear bottleneck**: on 15 counting questions, M3-Focus stays at **53.3%** (8B), **46.7%** (Gemma-3), **40.0%** (30B), and **33.3%** (4B) because 25 discrete frames still miss fast repeated actions. We also show how `3.25` test hours here complements our 7-day `EgoLifeQA Jake 500` study (**55.2%**), though true audio-visual multi-day integration remains future work."

---

### [3:30 – 4:00] Demo Cue & Wrap-up
*(Point to the Live Demo QR code in the header)*
> "You can scan this QR code for our **zero-upload browser demo**: you can drag the causal wall slider to lock/unlock future observations, replay our frozen 4-model (`Qwen3-VL-4B/8B/30B` & `Gemma-3-12B`) Test-150 traces, or test `C0/C1/C2` clarification dialogues locally in the browser with full privacy. Thank you, and happy to take questions!"

---

### Anticipated Q&A Prep
1. **Why did 30B-A3B `M3-Focus` (+rerank, 56.7%) score slightly lower than 30B `M2-causal` (59.3%)?**
   - On 30B-A3B, listwise text reranking occasionally displaced a tail-relevant clip outside top-3 while adding ~2.5s latency; meanwhile `M2-causal` keeps retrieval simple and relies on 30B-A3B's stronger short-context VLM reasoning (`855 ms` median).
2. **Wait—if indexing costs 648k tok/h, isn't M1 cheaper if a user only asks 5 questions per hour?**
   - Yes! We explicitly compute and report the break-even curve ($N^* = 66.4$ queries/h for `M2-causal`, $99.7$ for `M3-Focus`, or $\sim 9\text{--}13$ queries on an 8-min clip). Memory indexing wins in interactive assistants queried repeatedly over hours/days, and also makes latency `3–5x` lower at query time.
3. **Why did `C2+` (`grounded_guarded`) get `0%` unnecessary asks on 8B/30B (7.1% on Gemma-3) but miss some ambiguity?**
   - Requiring the VLM to enumerate $\ge 2$ explicit timestamped candidates makes it ultra-conservative (`0%` false alarms on 8B/30B clear questions, `7.1%` on Gemma-3), at the cost of a higher missed-ambiguity rate (`28.6%` on Gemma-3, `35.7%` on 30B, `85.7%` on 8B). Improving multi-candidate visual grounding is a clean next step.
4. **Does EgoMemory depend on `Qwen3-VL`, or does it generalize to another VLM family?**
   - Without tuning a single threshold, the exact same frozen pipeline transfers cleanly to `Google Gemma-3-12B-it` (`SigLIP` @ 896 px, 256 tokens/frame): `M3-Focus` improves Test-150 accuracy from `44.0%` (M1) to `50.0%` (+6.0 pts, $p = 0.0011$ vs M0) while cutting prompt tokens `2.2x` and latency `6.5x` (`26.1s` vs `170.4s`), and `C2` lifts RQ2 accuracy from `53.6%` to `57.1%`. We also openly note 1/900 format slip on Gemma-3 `M2-causal` (`"right"` instead of A/B/C/D letter, scored wrong).
