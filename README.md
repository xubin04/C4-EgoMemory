# C4 EgoMemory

**Live Demo** · [GitHub Pages Demo](https://xubin04.github.io/C4-EgoMemory/) · **Privacy** · [PRIVACY.md](PRIVACY.md) · **Deliverables** · [Poster (A2 PDF)](deliverables/poster/C4_EgoMemory_Poster_A2.pdf) · [Final Report (PDF)](deliverables/report/main.pdf) · [Walkthrough Video (MP4)](docs/assets/egomemory_demo.mp4)

> **Research Question:** Can a strictly causal episodic memory index (`clip.end <= query_time`) match or beat 64-frame long-context video QA (`M1`) at a fraction of query tokens and latency, and when should a visual assistant ask a clarifying question instead of guessing or always asking?
>
> **Headline Result (Frozen Test-150, zero future leakage):** Evaluated across **4 VLMs from 2 model families** (`Qwen3-VL-4B/8B/30B-A3B` and `Google Gemma-3-12B-it`). On `Qwen3-VL-8B-Instruct`, **M3-Focus** reaches **60.00%** (90/150; 94.0% evidence hit) vs. **53.33%** `M1` (`2.1x` fewer tokens, `3.0x` lower median latency; across all 4 VLMs, `2.1x–4.6x` fewer tokens and `1.7x–6.5x` lower median latency). On `Qwen3-VL-4B` (Edge), **M3-Focus** reaches **55.33%** vs. **46.00%** `M1` (`p = 0.0243`, surpassing 8B `M1` at `1.7x` lower latency). On `Qwen3-VL-30B-A3B`, **M2-causal** hits **59.33%** vs. **49.33%** `M1` (`p = 0.0237`, `4.6x` fewer tokens). On cross-family **`Gemma-3-12B-it`**, **M3-Focus** reaches **50.00%** vs. **44.00%** `M1` (`6.5x` lower latency, `2.2x` fewer tokens). On paired `ambiguity_test` (`n=28`), `guarded_rewrite (C2)` keeps **57.1%–60.7%** accuracy across all 4 models while cutting unnecessary asks from `100%` to `7.1%–14.3%`. Counting remains the main limitation (`33.3%–53.3%` on `n=15`).

## Frozen Test-150 Summary (4 Models across 2 Families, `temporal_validity = 100%`)

Memory bank built once with `Qwen/Qwen3-VL-8B-Instruct` over 25 videos (`3.2526 h`, `398` 30s clips, `1.24 MB` JSON, `647,948 tok/h`; amortized break-even vs `M1`: **66.4 queries/h** for `M2-causal`, **99.7 queries/h** for `M3-Focus`).

| Model (Family) | Best Memory / M1 | Acc (n=150) | Mem Recall@3 | Evid Hit | Avg Frames | Tok / Q | Median Latency |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-VL-4B` (Edge) | `M1` | 46.00% | 96.00% | 96.0% | 64.0 | 12,469 | 8,349 ms |
| `Qwen3-VL-4B` (Edge) | `M3-Focus-nr` | 54.00% | 53.33% | 90.7% | 24.5 | **5,274** | **1,405 ms** |
| `Qwen3-VL-4B` (Edge) | **`M3-Focus`** | **55.33%** | **62.00%** | **94.7%** | 24.6 | 5,990 | 4,791 ms |
| `Qwen3-VL-8B` (Mid) | `M0` (1-frame) | 45.33% | 6.00% | 6.0% | 1.0 | 336 | 465 ms |
| `Qwen3-VL-8B` (Mid) | `M1` (64-frame) | 53.33% | 96.00% | 96.0% | 64.0 | 12,488 | 13,849 ms |
| `Qwen3-VL-8B` (Mid) | `M2-causal` | 55.33% | 43.33% | 70.7% | 11.2 | **2,729** | **1,696 ms** |
| `Qwen3-VL-8B` (Mid) | **`M3-Focus`** | **60.00%** | 59.33% | **94.0%** | 24.5 | 5,987 | 4,584 ms |
| `Qwen3-VL-30B-A3B` | `M1` (64-frame) | 49.33% | 96.00% | 96.0% | 64.0 | 12,487 | 4,419 ms |
| `Qwen3-VL-30B-A3B` | **`M2-causal`** | **59.33%** | 43.33% | 70.7% | 11.2 | **2,735** | **855 ms** |
| `Gemma-3-12B-it` (Google) | `M1` (64-frame) | 44.00% | 96.00% | 96.0% | 64.0 | 17,476 | 170,432 ms |
| `Gemma-3-12B-it` (Google) | `M2-causal` | 48.00% | 43.33% | 70.7% | 11.2 | **3,596** | **8,774 ms** |
| `Gemma-3-12B-it` (Google) | **`M3-Focus`** | **50.00%** | **60.00%** | **94.7%** | 24.4 | 7,909 | 26,101 ms |

### Environment & Reproduction Commands

Tested with Python 3.12, `vllm 0.35.0`, `torch 2.14.0`, `transformers 5.25.1`, `Qwen/Qwen3-Embedding-0.6B` (dense embeddings), and OpenAI-compatible local `vLLM` endpoints (`--provider local --base-url ...`). First download `data_qaEgo4D/` (the 25 Test-150 `.mp4` videos and JSON annotations) from the [Google Drive dataset folder](https://drive.google.com/drive/folders/1qDjrVR6OmIt0hFpOwX9HNdNiGMwKWwpv).

```bash
# 1. Build causal memory bank (398 native 30s clips across 25 Test-150 videos)
python scripts/build_memory.py manifest --qa-json data_qaEgo4D/test/groundvqa-c4-short-test-150.json --split test --video-root data_qaEgo4D/test --output results/groundvqa/test/8b/memory/clip_manifest.jsonl
python scripts/build_memory.py caption --qa-json data_qaEgo4D/test/groundvqa-c4-short-test-150.json --data-root data_qaEgo4D/test --manifest results/groundvqa/test/8b/memory/clip_manifest.jsonl --output-dir results/groundvqa/test/8b/memory --image-max-side 640 --provider local --model Qwen/Qwen3-VL-8B-Instruct --base-url http://127.0.0.1:8150/v1
python scripts/build_memory.py hierarchy --memory-dir results/groundvqa/test/8b/memory --provider local --model Qwen/Qwen3-VL-8B-Instruct --base-url http://127.0.0.1:8150/v1

# 2. Run Frozen Test-150 (RQ1)
python scripts/evaluate.py groundvqa --qa-json data_qaEgo4D/test/groundvqa-c4-short-test-150.json --memory-dir results/groundvqa/test/8b/memory --output-dir results/groundvqa/test/8b/rq1 --methods M0 M1 M2-text M2 M2-causal M3-Focus-no-rerank M3-Focus --semantic-retrieval --emb-provider local --emb-model Qwen/Qwen3-Embedding-0.6B --emb-base-url http://127.0.0.1:8151/v1 --provider local --model Qwen/Qwen3-VL-8B-Instruct --base-url http://127.0.0.1:8150/v1

# 3. Run paired Ambiguity Test-28 (RQ2)
python scripts/run_clarify_and_count.py ambiguity-eval --qa-json data_qaEgo4D/test/ambiguity_test.json --video-root data_qaEgo4D/test --output-dir results/groundvqa/test/8b/rq2 --provider local --model Qwen/Qwen3-VL-8B-Instruct --base-url http://127.0.0.1:8150/v1

# 4. Recompute statistical tests, lookback/counting breakdowns, 6 figures & demo export (no GPU needed)
python scripts/build_final_artifacts.py
```

---

## Historical Development & Pilot Logs (Superseded by Frozen Test-150 Above)

> **Note:** Sections below preserve early milestone logs (`dev-20`, `dev-149`, and `DAY1 10-question pilot`) for provenance. All headline conclusions, tables, poster figures, and the final report use the **Frozen Test-150 & Ambiguity Test-28** evaluation summarized at the top of this README.

**A+C 开发集更新** · [时间戳记忆的抽帧与查询成本对照](reports/AC_FOCUS.md) · [复现实验](docs/AC_FOCUS_RUN.md) · [脱敏结果](results/ac_focus)

**M2+ 时间范围与重复事件检索** · [500 题对照与两张分析图](reports/EGOLIFEQA_EVENTS.md)

相同的公开字幕和 DeepSeek-V3.2 下，主实验从 269 提高到 276 题，严格证据命中从 113 增至 125 题。多时刻题完整覆盖仍为 5/48。该结果来自扩展方法，原版 EgoGPT 的 GPU 实验仍需另跑。

**EgoGPT 视频问答** · [租卡前先用三题试跑](docs/EGOGPT_VIDEO_QA.md) · [已验证的检索与视频时间记录](results/egolifeqa/videoqa_smoke)

新增 paper3 固定三段检索，保留 native 上游分支。GPU 入口支持同一候选、同一模型下的纯字幕和原视频取证对照。CUDA 权重推理尚待验证。

**EgoLifeQA · Jake 500 题** · [检索消融、模型对照与证据分析](reports/EGOLIFEQA_JAKE.md) · [复跑与多卡建库步骤](docs/EGOLIFEQA_JAKE_RUN.md)

在公开视听字幕上，DeepSeek-V3.2 用句子和片段融合检索答对 269/500 题。无证据对照答对 157 题。仅 88 题同时答对并严格命中标注时刻。官方 EgoGPT 从视频生成描述的完整运行仍待 GPU 验证。

**M2-Official** · [20 题实验报告与图表](reports/M2_OFFICIAL_DEV.md) · [官方 EgoRAG 接入和租卡运行步骤](docs/M2_OFFICIAL_RUN.md)

早期开发里程碑仓库记录（已由上方 Frozen Test-150 终版全量接续）：面向课程 Track C4 的三人完整项目仓库。早先首批提交集中交付 **A（视频片段索引）+ C（分层检索与问答）**，现已完成全部 4 模型 Test-150 与 Test-28 评测及网页/海报/报告交付。

面向课程 C4 EgoMemory 项目的 A（视频索引）与 C（检索问答）模块。实现以
[EgoLife / EgoButler](https://arxiv.org/abs/2503.03803) 为主要方法参考：

1. 原生 30 秒 clip 索引；
2. Qwen3-VL EgoGPT-style 视觉-音频 caption；
3. clip → hour → day 层级记忆；
4. day → hour → Top-3 clip 粗到细检索；
5. 逐 clip 问题相关 evidence card 和细粒度证据帧复核；
6. 带原始 transcript、时间戳、源视频和 frame ID 的证据包；
7. 所有基线共享同一 Qwen3-VL 回答器。

> 本项目使用 `Qwen/Qwen3-VL-8B-Instruct` 替代 EgoGPT 的 caption/answering
> 角色，不声称复现论文中微调后的 EgoGPT。

## 方法

| 方法 | 说明 |
|---|---|
| M0 | Current Frame Only |
| M1 | 64 个历史均匀采样帧 |
| M2 | EgoLife-style hierarchical EgoRAG，Top-3 30 秒 clips |
| M2+ | M2 + object/event/state-aware evidence fusion |

保留了原项目的绝对时间轴、源视频边界、BM25、无未来证据过滤、6 秒结构化
观察、object/event ID、API 缓存与重试。

## 实测结果

### 早期开发集快照（Superseded Dev-20 / Pilot 记录）

早先开发期数据使用 `data/qaego4d`（开发集 20 题、早期 149 题版本，共 28 个视频、
3.5881 小时和 433 个原生 30 秒片段；测试集后已重整并冻结为上方的 `Test-150` 正式评测集）。

| 方法 | Answer Accuracy | Evidence Hit / Recall@3 | Temporal Validity | Tokens/query |
|---|---:|---:|---:|---:|
| M0 | 40% | 0% | 100% | 571 |
| M1 | 55% | 60%* | 100% | 14,111 |
| M2 | **60%** | 50% | 100% | 18,751 |

该早先 Dev-20 阶段实验使用硅基流动 `Qwen/Qwen3-VL-8B-Instruct`：41/41 个片段用约
1 FPS 连续观察建库成功，所有回答请求成功。`*` M1 使用 64 个点帧，不能与
Top-3 clip 严格等价比较。早期 149 题版本当时保持未运行，不参与调参；终版 4 模型实验已迁移至本地 OpenAI-compatible `vLLM` 完成。
完整说明见
[EgoLife 方法复现与数据整改报告](reports/EgoLife论文方法复现与数据整改报告_2026-12-12.md)。

![GroundVQA paper-style results](results/groundvqa/dev/paper_method_v3/evaluation/summary/accuracy_retrieval_summary.png)

下面的 DAY1 10 题表是旧数据 pilot，仅用于回归参考。

数据：DAY1，137 个 MP4，约 1.138 小时，10 道 EgoLifeQA。

| 方法 | Answer Accuracy | Evidence Recall | Temporal Validity | E2E Latency | Tokens/query |
|---|---:|---:|---:|---:|---:|
| M0 | 10% | 0% | 100% | 2.87 s | 598 |
| M1 | 40% | 50% | 100% | 19.80 s | 19,551 |
| M2 flat ablation | 40% | 60% | 100% | 5.42 s | 9,427 |
| M2 EgoRAG | 40% | 60% | 100% | 5.44 s | 9,427 |
| M2+ | 30% | 70% | 100% | 10.86 s | 9,920 |

![Accuracy and retrieval](results/egorag/evaluation/accuracy_retrieval_comparison.png)

当前只有一天、两个小时桶，因此 flat 与 hierarchical 的候选范围相同；不能用
这个子集宣称层级检索优于 flat。M2+ 提高了召回但没有提高答案准确率，所以默认
方法仍是原版 M2。

## 仓库结构

```text
src/egomemory/
  __init__.py               # 公开接口导出
  video.py                  # 时间工具、VideoTimeline 与 30 秒 clip manifest
  datasets.py               # GroundVQA / EgoLifeQA 防泄漏公开数据集加载
  vlm.py                    # Qwen3-VL clip caption、改写、证据卡与回答器
  memory.py                 # SRT 对齐、实体事件关联、层级记忆与摘要构建
  retrieval.py              # BM25、语义向量与 day -> hour -> Top-3 clip 检索
  clarify.py                # 歧义追问守卫与事件计数辅助
  strategies.py             # M0/M1/M2/M2-EgoRAG 与 AC Focus 抽帧策略
  service.py                # M0/M1/M2/M2+ 统一入口 ACService
  egolife.py                # EgoLife (A1_JAKE) 与官方 EgoRAG 适配及离线评分
scripts/                    # build_memory.py / evaluate.py / run_clarify_and_count.py / plot_results.py
tests/                      # 6 个核心测试套件（时间截止、层级检索、服务与 EgoLife）
results/egorag/             # 可核验 CSV 与图表
docs/                       # 在线网页 Demo（index.html）及迁移运行说明
reports/                    # 完整中文结果报告
```

## 安装

```bash
git clone <repository-url>
cd C4-EgoMemory
python -m venv .venv
```

Windows PowerShell：

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
python -m pytest -q
```

当前版本运行 `python -m pytest -q` 通过（22 passed，无 torch 环境 1 skipped）。

## 数据目录

原始视频和字幕不上传 GitHub。本项目的 `data_qaEgo4D/` 完整视频与最新版标注包（3 个 `dev` 视频 + 25 个 `test` 视频，共 28 个 `.mp4` 及 4 份含 `query_time_sec` 的 JSON 标注）已托管在公开只读 Google Drive：

- **Google Drive 数据集目录**：[C4-EgoMemory / data_qaEgo4D](https://drive.google.com/drive/folders/1qDjrVR6OmIt0hFpOwX9HNdNiGMwKWwpv)（下载后覆盖至仓库根目录 `data_qaEgo4D/` 即可直接运行评测）

如果同时复现 `A1_JAKE` / `vedio_test_20` 实验，请把课程原始数据放到：

```text
data/
  A1_JAKE/DAY1/*.mp4
  EgoLifeCap/DenseCaption/...
  EgoLifeCap/Transcript/...
  EgoLifeQA.json
```

当前脚本默认仍兼容课程原目录名 `vedio_test_20/`；也可以通过参数显式指定：

```powershell
python scripts/build_memory.py manifest --video-root data/A1_JAKE/DAY1 --output results/egorag/clip_manifest.jsonl
python scripts/build_memory.py caption --data-root data --manifest results/egorag/clip_manifest.jsonl --output-dir results/egorag/memory_qwen --workers 3
python scripts/build_memory.py hierarchy --memory-dir results/egorag/memory_qwen
python scripts/evaluate.py groundvqa --qa-json data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json --memory-dir results/egorag/memory_qwen --output-dir results/egorag/evaluation
```

调用模型前，在本地设置 `SILICONFLOW_API_KEY`。不要把真实密钥写入 `.env.example`
或提交到 GitHub。

## B 模块交接文件

C 模块只依赖三个稳定文件：

- `clip_memory.jsonl`
- `hour_summaries.jsonl`
- `day_summaries.jsonl`

详细字段、合并方式与分支流程见 [同学接入指南](docs/INTEGRATION_GUIDE.md)。

## 历史过程归档与参考文档

- [历史 EgoLife 方法复现与数据整改报告](reports/EgoLife论文方法复现与数据整改报告_2026-12-12.md)
- [旧版 GroundVQA 结果报告](reports/GroundVQA_新增数据AC评估与数据改进报告.md)
- [数据审计与改进建议](reports/数据审计与改进建议.md)
- [迁移审计与函数映射](docs/AC_EGOLIFE_MIGRATION_PLAN.md)
- [Frozen Test-150 汇总 JSON](results/groundvqa/test/analysis_summary.json)（终版权威数据）
- [早期 Dev-20 汇总 CSV](results/groundvqa/dev/paper_method_v3/evaluation/summary/experiment_summary.csv)
- [早期 Dev-20 M2 成本统计](results/groundvqa/dev/paper_method_v3/evaluation/m2/cost_metrics.json)
- [项目上下文](PROJECT_CONTEXT.md)

## 致谢与数据来源

本项目在方法设计与评测基准上受益于以下开源研究工作，仅用于课程学习与学术复现：

- **[EgoLife / EgoButler](https://arxiv.org/abs/2503.03803)**（CVPR 2025 · [官方代码](https://github.com/EvolvingLMMs-Lab/EgoLife)）：提供 30 秒原生片段索引、clip → hour → day 层级记忆架构、EgoRAG 检索思路及 `A1_JAKE` 多日评测基准。
- **[Ego4D](https://ego4d-data.org/) / [GroundVQA](https://github.com/hjr-1/GroundVQA)（QaEgo4D）**：`data_qaEgo4D/` 短视频片段与第一视角问答基准均基于 Ego4D 与 GroundVQA 构建与整理；数据使用请同时遵循上游 Ego4D 与 EgoLife 的开源许可协议。

