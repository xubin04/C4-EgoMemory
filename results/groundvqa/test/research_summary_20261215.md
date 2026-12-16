# C4-EgoMemory Multi-Model Exploration & Frozen Benchmark Synthesis (2026-12-15)

> **Historical Pre-Freeze Snapshot:** Superseded by [`analysis_summary.json`](analysis_summary.json) and the final report/README (e.g., frozen `4B M3-Focus-no-rerank` accuracy is `54.00%`, median latency `1,405 ms`).

- Test set: 25 videos, 150 questions (counting: 15, non-counting: 135), 3.2526 video hours, 398 native 30s clips

## 1. Memory Construction Cost (Shared Test Bank, Qwen/Qwen3-VL-8B-Instruct, 16 frames/clip @ 640px)
- Clips OK: 398/398 (errors: 0)
- Captioning: 1,908,964 in + 100,292 out tokens (1293.8s)
- Hierarchy (25h+25d): 79,929 in + 18,356 out tokens (121.1s)
- Storage: 1,297,573 bytes (1267.2 KB); 647,948 tokens/video-hour

## 2. Frozen Test 150 Multi-Model Comparison (RQ1, temporal_validity=1.0, answer_errors=0)
| Model | Method | Acc | Count Acc | Non-Count Acc | Mem Recall@3 | Evid Hit | Avg Frames | Avg Tok/q | Median Lat | P95 Lat |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-4B (Edge) | M0 | 40.00% | 40.0% | 40.0% | 6.00% | 6.0% | 1.0 | 333 | 334 ms | 566 ms |
| Qwen3-VL-4B (Edge) | M1 | 46.00% | 40.0% | 46.7% | 96.00% | 96.0% | 64.0 | 12,469 | 8,349 ms | 18,716 ms |
| Qwen3-VL-4B (Edge) | M2-text | 41.33% | 33.3% | 42.2% | 45.33% | 45.3% | 0.0 | 582 | 450 ms | 924 ms |
| Qwen3-VL-4B (Edge) | M2-causal | 49.33% | 40.0% | 50.4% | 43.33% | 70.7% | 11.2 | 2,722 | 636 ms | 1,541 ms |
| Qwen3-VL-4B (Edge) | M3-Focus-no-rerank | 53.33% | 33.3% | 55.6% | 53.33% | 90.7% | 24.5 | 5,275 | 1,542 ms | 3,403 ms |
| Qwen3-VL-8B (Mid) | M0 | 45.33% | 40.0% | 45.9% | 6.00% | 6.0% | 1.0 | 336 | 465 ms | 786 ms |
| Qwen3-VL-8B (Mid) | M1 | 53.33% | 60.0% | 52.6% | 96.00% | 96.0% | 64.0 | 12,488 | 13,849 ms | 18,381 ms |
| Qwen3-VL-8B (Mid) | M2 | 54.00% | 46.7% | 54.8% | 43.33% | 44.0% | 7.5 | 3,870 | 2,446 ms | 3,441 ms |
| Qwen3-VL-8B (Mid) | M2-text | 45.33% | 46.7% | 45.2% | 45.33% | 45.3% | 0.0 | 581 | 741 ms | 1,408 ms |
| Qwen3-VL-8B (Mid) | M2-causal | 55.33% | 53.3% | 55.6% | 43.33% | 70.7% | 11.2 | 2,729 | 1,696 ms | 3,366 ms |
| Qwen3-VL-8B (Mid) | M3-Focus-no-rerank | 58.67% | 53.3% | 59.3% | 52.00% | 90.0% | 24.4 | 5,280 | 3,519 ms | 6,614 ms |
| Qwen3-VL-8B (Mid) | M3-Focus | 60.00% | 53.3% | 60.7% | 59.33% | 94.0% | 24.5 | 5,987 | 4,584 ms | 7,572 ms |
| Qwen3-VL-30B-A3B (MoE) | M0 | 39.33% | 40.0% | 39.3% | 6.00% | 6.0% | 1.0 | 343 | 579 ms | 1,437 ms |
| Qwen3-VL-30B-A3B (MoE) | M1 | 49.33% | 33.3% | 51.1% | 96.00% | 96.0% | 64.0 | 12,487 | 4,419 ms | 9,894 ms |
| Qwen3-VL-30B-A3B (MoE) | M2-text | 46.67% | 33.3% | 48.1% | 45.33% | 45.3% | 0.0 | 582 | 749 ms | 1,550 ms |
| Qwen3-VL-30B-A3B (MoE) | M2-causal | 59.33% | 40.0% | 61.5% | 43.33% | 70.7% | 11.2 | 2,735 | 855 ms | 1,634 ms |
| Qwen3-VL-30B-A3B (MoE) | M3-Focus-no-rerank | 58.67% | 33.3% | 61.5% | 52.00% | 90.7% | 24.4 | 5,284 | 1,011 ms | 2,385 ms |
| Qwen3-VL-30B-A3B (MoE) | M3-Focus | 56.67% | 33.3% | 59.3% | 54.67% | 92.0% | 24.3 | 5,999 | 3,352 ms | 6,064 ms |

## 3. Error Quadrants on 8B Frozen Test 150
- M0: {'retrieved_and_correct': 4, 'retrieved_but_wrong': 5, 'missed_but_correct': 64, 'missed_and_wrong': 77}
- M1: {'retrieved_and_correct': 77, 'retrieved_but_wrong': 67, 'missed_but_correct': 3, 'missed_and_wrong': 3}
- M2: {'retrieved_and_correct': 35, 'retrieved_but_wrong': 30, 'missed_but_correct': 46, 'missed_and_wrong': 39}
- M2-text: {'retrieved_and_correct': 32, 'retrieved_but_wrong': 36, 'missed_but_correct': 36, 'missed_and_wrong': 46}
- M2-causal: {'retrieved_and_correct': 37, 'retrieved_but_wrong': 28, 'missed_but_correct': 46, 'missed_and_wrong': 39}
- M3-Focus-no-rerank: {'retrieved_and_correct': 51, 'retrieved_but_wrong': 27, 'missed_but_correct': 37, 'missed_and_wrong': 35}
- M3-Focus: {'retrieved_and_correct': 62, 'retrieved_but_wrong': 27, 'missed_but_correct': 28, 'missed_and_wrong': 33}

## 4. Frozen ambiguity_test 28 Comparison (RQ2: 14 Ambiguous + 14 Clear Pairs)
| Model | Method | Total Acc | Amb Acc (/14) | Clear Acc (/14) | Asked | Unnecessary Rate | Missed Amb Rate |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-4B | guess | 53.57% (15/28) | 50.0% (7/14) | 57.1% (8/14) | 0/28 | 0.0% | 100.0% |
| Qwen3-VL-4B | always_append | 64.29% (18/28) | 71.4% (10/14) | 57.1% (8/14) | 28/28 | 100.0% | 0.0% |
| Qwen3-VL-4B | ask_if_proposed | 60.71% (17/28) | 57.1% (8/14) | 64.3% (9/14) | 5/28 | 21.4% | 85.7% |
| Qwen3-VL-4B | guarded_rewrite | 60.71% (17/28) | 57.1% (8/14) | 64.3% (9/14) | 3/28 | 7.1% | 85.7% |
| Qwen3-VL-4B | grounded_raw | 42.86% (12/28) | 42.9% (6/14) | 42.9% (6/14) | 15/28 | 50.0% | 42.9% |
| Qwen3-VL-4B | grounded_guarded | 50.00% (14/28) | 50.0% (7/14) | 50.0% (7/14) | 7/28 | 7.1% | 57.1% |
| Qwen3-VL-8B | guess | 57.14% (16/28) | 64.3% (9/14) | 50.0% (7/14) | 0/28 | 0.0% | 100.0% |
| Qwen3-VL-8B | always_append | 50.00% (14/28) | 50.0% (7/14) | 50.0% (7/14) | 28/28 | 100.0% | 0.0% |
| Qwen3-VL-8B | ask_if_proposed | 50.00% (14/28) | 50.0% (7/14) | 50.0% (7/14) | 27/28 | 92.9% | 0.0% |
| Qwen3-VL-8B | guarded_rewrite | 57.14% (16/28) | 64.3% (9/14) | 50.0% (7/14) | 14/28 | 14.3% | 14.3% |
| Qwen3-VL-8B | grounded_raw | 57.14% (16/28) | 64.3% (9/14) | 50.0% (7/14) | 3/28 | 7.1% | 85.7% |
| Qwen3-VL-8B | grounded_guarded | 57.14% (16/28) | 64.3% (9/14) | 50.0% (7/14) | 2/28 | 0.0% | 85.7% |
| Qwen3-VL-30B-A3B | guess | 57.14% (16/28) | 50.0% (7/14) | 64.3% (9/14) | 0/28 | 0.0% | 100.0% |
| Qwen3-VL-30B-A3B | always_append | 67.86% (19/28) | 64.3% (9/14) | 71.4% (10/14) | 28/28 | 100.0% | 0.0% |
| Qwen3-VL-30B-A3B | ask_if_proposed | 67.86% (19/28) | 64.3% (9/14) | 71.4% (10/14) | 28/28 | 100.0% | 0.0% |
| Qwen3-VL-30B-A3B | guarded_rewrite | 60.71% (17/28) | 64.3% (9/14) | 57.1% (8/14) | 14/28 | 14.3% | 14.3% |
| Qwen3-VL-30B-A3B | grounded_raw | 57.14% (16/28) | 50.0% (7/14) | 64.3% (9/14) | 14/28 | 35.7% | 35.7% |
| Qwen3-VL-30B-A3B | grounded_guarded | 57.14% (16/28) | 50.0% (7/14) | 64.3% (9/14) | 9/28 | 0.0% | 35.7% |
