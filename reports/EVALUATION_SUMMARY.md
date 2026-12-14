# C4-EgoMemory Evaluation Summary

All reported metrics come directly from curated CSV/JSON outputs preserved under `results/`. Every pipeline enforces strict query-time causality (`end_time <= query_time`) and isolates evaluation labels (`answer`, `temporal_windows`) from retrieval and answering stages.

---

## 1. GroundVQA Dev (`n = 20`) — Core A+C Baselines & EgoRAG (`paper_method_v3`)

Source: [`results/groundvqa/dev/paper_method_v3/evaluation/summary/experiment_summary.csv`](../results/groundvqa/dev/paper_method_v3/evaluation/summary/experiment_summary.csv), [`results/groundvqa/dev/paper_method_v3/evaluation/error_analysis/error_summary.json`](../results/groundvqa/dev/paper_method_v3/evaluation/error_analysis/error_summary.json).

| Experiment | Method | Questions | Answer Accuracy | Recall@3 / Hit | Temporal Validity | Avg Tokens/Query | Avg E2E Latency (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `shared-v3` | `M0` (current frame) | 20 | 40.0% | 0.0% | 100% | 570.6 | 2,792.6 |
| `shared-v3` | `M1` (64 uniform frames) | 20 | 55.0% | 60.0% | 100% | 14,110.9 | 12,698.1 |
| `paper-v3` | `M2` (EgoRAG Top-3 clips) | 20 | **60.0%** | 50.0% | 100% | 18,751.2 | 11,116.9 |

**M2 Error Quadrants (`n = 20`)**: `retrieved_and_correct = 8`, `missed_but_correct = 4`, `retrieved_but_wrong = 2`, `missed_and_wrong = 6`.

---

## 2. GroundVQA Dev (`n = 20`) — AC Focus Visual Readout & Token Budget

Source: [`results/ac_focus/coverage.csv`](../results/ac_focus/coverage.csv), [`results/ac_focus/cached_scores.csv`](../results/ac_focus/cached_scores.csv).

| Coverage Method | Clock Verified | Questions | Hit (1+ frame) | Hit (2+ frames) | Total Frames |
|---|---|---:|---:|---:|---:|
| `M0` | `decoded` | 20 | 3 | 0 | 20 |
| `M1` | `decoded` | 20 | 19 | 14 | 1,280 |
| `M2-Frames` | `decoded` | 20 | 16 | 15 | 1,280 |
| `M2-Focus` | `decoded` | 20 | 19 | 18 | 1,275 |
| `M2-Dual` | `decoded` | 20 | **20** | **19** | 1,273 |

| Cached Answer Policy | Correct (`/20`) | Avg Query Tokens |
|---|---:|---:|
| `M0` | 6 | 574.2 |
| `M1` | **16** | 14,116.2 |
| `M2-text` | 14 | **2,877.1** |
| `M2-Budget` | **16** | **5,444.1** |
| `M2-grounded` | 8 | 10,042.8 |
| `M2-short-grounded` | 10 | 11,298.0 |

![AC Focus Comparison](../results/ac_focus/comparison.png)

---

## 3. GroundVQA Dev (`n = 20`) — Official EgoRAG Adapter Comparison

Source: [`results/groundvqa/dev/official_comparison/metrics.csv`](../results/groundvqa/dev/official_comparison/metrics.csv).

- Best exploratory score reached `15/20` (`rerank/full/D`, `10/20` hits, `3,416.0` tokens/query), dropping to `12/20` under choice rotation (`rerank/rotate/D`), while `clip/cards/Q` scored `12/20` (`9/20` hits, `4,064.6` tokens/query) and `no evidence/D` scored `11/20`.

![Official Comparison Outcomes](../results/groundvqa/dev/official_comparison/outcomes.png)

---

## 4. Visual Ambiguity Clarification Pilot (`n = 10`, Dev Pairs)

Source: [`results/ac_focus/dialog_summary.csv`](../results/ac_focus/dialog_summary.csv), [`results/ac_focus/pilot_scores.json`](../results/ac_focus/pilot_scores.json).

| Policy | Questions | Correct | Follow-ups Asked | Asked on Clear Inputs | Ambiguous Solved (`/5`) |
|---|---:|---:|---:|---:|---:|
| `guess` (direct M1) | 10 | 8 | 0 | 0 | 3 |
| `always_append` | 10 | 8 | 10 | 5 | 3 |
| `ask_if_proposed` | 10 | 8 | 10 | 5 | 3 |
| `guarded_rewrite` | 10 | **10** | 5 | **0** | **5** |

Counting pilot (`n = 2` dev counting questions): `direct = 1`, `units_full = 1`, `units_recent = 1`, `recent_mcq = 0`.

---

## 5. EgoLifeQA (`A1_JAKE`, `n = 500`) — Multi-Day Retrieval & Answer Scaling

Source: [`results/egolifeqa/jake/comparison/summary.csv`](../results/egolifeqa/jake/comparison/summary.csv).

| Run | Answer Accuracy | Hits (`/500`) | All Hits | Joint | Avg Tokens | Avg Request Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `prior_deepseek` (no evidence) | 31.4% (157/500) | 0 | 0 | 0 | 444.9 | 2,161.6 |
| `prior_qwen` (no evidence) | 33.2% (166/500) | 0 | 0 | 0 | 473.5 | 619.1 |
| `agent_qwen` (upstream agent) | 43.8% (219/500) | 84 | 79 | 61 | 6,541.5 | 3,388.2 |
| `mix_deepseek` (cue + clip BGE) | **53.8%** (269/500) | **113** | **109** | **88** | **975.4** | 2,354.9 |
| `rotate_deepseek` (choice rotation) | 54.0% (270/500) | 113 | 109 | 87 | 975.4 | 2,331.2 |

![EgoLifeQA Answers](../results/egolifeqa/jake/comparison/answers.png)

### Temporal Intent & Event-Window Routing (`n = 500`)

Source: [`results/egolifeqa/jake_events/comparison/stages.csv`](../results/egolifeqa/jake_events/comparison/stages.csv), [`results/egolifeqa/jake_events/comparison/paired.csv`](../results/egolifeqa/jake_events/comparison/paired.csv).

- Adding temporal window and spread filtering (`mix -> event_window`) improved strict Top-3 evidence hits from `113/500` to `125/500` (`+2.40 pp`, paired McNemar `p = 0.000488`) with `0` regressions on single- or multi-target hits (`12` gained, `0` lost).
- Adding key-term matching (`window_terms`) reached `129/500` hits (`+3.20 pp`, McNemar `p = 0.00249`).

![Jake Event Routing Outcomes](../results/egolifeqa/jake_events/comparison/outcomes.png)
