# GroundVQA 新增数据 A+C 评估与数据改进报告

更新时间：2026-12-12

## 1. 结论先行

本轮以 `data/qaego4d` 为唯一权威数据源：开发集 3 个视频、20 题，测试集
25 个视频、149 题。根目录的 `groundvqa-c4-short-test-150.json` 是旧版本，
比最终测试集多一题 `Where is the plate?`，不应再用于实验。

新的 A+C 流水线已经能完成原生 30 秒索引、Qwen3-VL EgoGPT-style 片段字幕、
小时/日摘要、Top-3 分层检索、时间截止过滤和证据包构建。开发集上所有方法的
时间证据有效率都是 100%，说明没有读取未来证据。

最重要的实测结论是：8 帧与 16 帧的论文式 M2 Evidence Recall@3 都是 45%。
因此，单纯增加图片采样不能解决当前瓶颈。加入时间多样性融合的 M2+ 从 8 帧的
50% 提高到 16 帧的 55%，说明主要问题是同一对象或动作重复出现时，Top-3 容易
被相邻、相似但错误的片段占满。

当前不能给出完整答案准确率。8 帧 M2 只有 9/20 次回答请求成功，其中 4/9 正确
（44.4%）；其余请求及 16 帧 M2+ 全部受到 OpenRouter 402 预算限制。20% 的
“总体准确率”只是把 API 失败计错后的运行结果，不是算法的最终准确率，不能用于
课程结论或方法比较。

## 2. 数据规模与完整性

| 项目 | 开发集 | 测试集 | 合计 |
|---|---:|---:|---:|
| 视频数 | 3 | 25 | 28 |
| 题目数 | 20 | 149 | 169 |
| 视频时长 | 0.3355 h | 3.2526 h | 3.5881 h |
| 原生 30 秒片段 | 41 | 392 | 433 |
| 平均每视频题数 | 6.67 | 5.96 | 6.04 |
| 视频标注时长与实测误差 >0.2 秒 | 0 | 0 | 0 |
| 显式 `query_time_sec` | 0 | 0 | 0 |

所有 28 个 MP4 容器都检测到音频流，但当前数据目录没有与视频对齐的转写文件。
音频流是否包含可用语音仍需做 ASR 后抽检。当前 Qwen 建库只使用画面，因此还不
是完整的视觉—音频 EgoGPT-style captioning。

![数据质量概览](../results/groundvqa/data_audit/dataset_quality_overview.png)

完整逐题审计见：

- `results/groundvqa/data_audit/dataset_audit.json`
- `results/groundvqa/data_audit/question_audit.csv`

## 3. 当前方法与 EgoLife 的对应关系

| EgoLife / EgoButler 环节 | 本项目实现 |
|---|---|
| 连续 30 秒片段 caption | Qwen3-VL-8B 对每个原生 30 秒片段做 EgoGPT-style caption；不声称复现微调 EgoGPT |
| 多级记忆 | `clip_memory.jsonl` → `hour_summaries.jsonl` → `day_summaries.jsonl` |
| 粗到细检索 | day → hour → Top-3 30 秒 clip |
| 论文主设置 | 文本相似度、Top-3、固定 Qwen 回答器，即 M2 |
| re-querying | 已加入只读取公开问题文本的 Qwen query rewriter；不读取选项、答案或时间窗口 |
| 细粒度证据 | Top-3 30 秒片段内保留原始 frame ID、时间戳和可选 6 秒结构化观察 |
| 扩展方法 | M2+ 对重复事件进行时间多样性融合，并保留 B 模块 object/event/state-change 接口 |

测试标签被拆成独立的 `GroundVQAGroundTruth`。检索和回答结束后，评估器才读取
答案与 `temporal_windows`，因此不会用标注反向选择证据。

## 4. 开发集检索结果

### 4.1 主结果

| 配置 | 方法 | 证据命中率 | 时间有效率 | 平均检索延迟 | 记忆大小 |
|---|---|---:|---:|---:|---:|
| 8 帧/30 秒 | M0 当前帧 | 0% | 100% | <1 ms | 0 |
| 8 帧/30 秒 | M1 64 个均匀帧 | 60% | 100% | <1 ms | 0 |
| 8 帧/30 秒 | M2 flat | 45% | 100% | 0.85 ms | 114,819 B |
| 8 帧/30 秒 | M2 EgoRAG | 45% | 100% | 0.85 ms | 114,819 B |
| 8 帧/30 秒 | M2+ | 50% | 100% | 0.85 ms | 114,819 B |
| 16 帧/30 秒 | M2 flat | 45% | 100% | 0.85 ms | 161,464 B |
| 16 帧/30 秒 | M2 EgoRAG | 45% | 100% | 0.95 ms | 161,464 B |
| 16 帧/30 秒 | M2+ | **55%** | 100% | 1.00 ms | 161,464 B |

![检索消融](../results/groundvqa/dev/summary/retrieval_ablation.png)

注意：M1 使用 64 个点帧，不是 Top-3 clip，因此它的 60% 是“是否有任一点落入
标注窗口”，不能与 M2 的 Recall@3 做严格公平比较。它只说明长上下文均匀采样在
短视频、较宽时间窗口上有较高机会碰到答案。

M2 flat 与 M2 完全相同不是实现错误。每个新视频只有约 4–8 分钟，均只有一个日桶
和一个小时桶，层级检索没有机会缩小候选范围。若要证明 day/hour 层级的价值，
必须增加连续多小时或多日的数据。

### 4.2 消融结论

- Qwen re-querying：Recall@3 从 45% 降至 40%，平均额外延迟约 1.21 秒、约
  119 tokens/题。该功能保留用于复现实验，但不应设为当前默认策略。
- 16 帧建库：M2 仍为 45%，M2+ 提升到 55%；建库 tokens/视频小时从约
  484,921 增加到 869,320，增加约 79%，记忆文件增加约 41%。
- 时间多样性：M2+ 相比相同 16 帧 M2 提升 10 个百分点，说明重复动作/对象排序
  比画面采样密度更值得优先优化。
- 所有配置时间有效率 100%，绝对时间、源视频边界和 no-future 过滤工作正常。

## 5. 为什么还会漏检

### 5.1 极短证据与 30 秒语义压缩冲突

开发集 8/20 题的证据不超过 2 秒，13/20 不超过 5 秒；测试集分别为 43/149
和 74/149。测试集 102/149（68.5%）的证据不超过 10 秒。一个 1 秒动作被压进
250 词以内的 30 秒字幕时，很容易被更显眼的动作覆盖。

典型例子包括铺毯颜色、拿起扳手、放鞋、关门等。正确策略不是把主要检索单元
改回 6 秒，而是保留论文式 Top-3 30 秒检索，再在三个入选片段内部检索 6 秒
观察或 1 FPS 帧作为最终证据。

### 5.2 重复事件导致 Top-3 被相邻片段占满

扳手、钻头、割草机和文件在同一视频中多次出现。BM25 能找到对象，却不能总是
区分“拿起之前”“第一次”“最后放下”等事件阶段。M2+ 的时间多样性已改善这一点，
但真正稳定的方案仍需要 B 模块提供跨片段一致的 `object_id`、`event_id` 和
状态变化链。

### 5.3 caption 中有信息，但问题与表达不一致

例如题目使用 `spanner`，caption 使用 `wrench`；题目问 `carpet`，caption 写
`rug`。确定性同义词扩展已经加入，但关系词和阶段仍难以用纯 BM25 表达。Qwen
重写本轮没有带来提升，说明不能把“增加一个 LLM 调用”等同于检索优化。

### 5.4 音频尚未进入记忆

28 个视频都有音频流，但没有转写。当前的 `original_transcript` 为空，涉及读出
文字、名称、谈话或听觉线索的问题会系统性吃亏。代码已支持按视频文件名匹配的
相对时间 SRT，例如 `dev_1.mp4` 对应 `dev_1.srt`，但仍需先运行 ASR。

## 6. 数据中仍需修改的问题

### 6.1 最高优先级

1. 为每题增加 `query_time_sec`。当前只能默认问题发生在视频末尾，这不等同于
   EgoLife 的在线历史截止语义。`query_time_sec` 必须晚于所有允许证据窗口，且
   检索只能读取这个时间之前完成的片段。
2. 为 28 个视频生成带词级或句级时间戳的 ASR，导出为与视频同名的相对时间 SRT；
   随机抽检人名、物体名、数字和否定词。
3. 对所有不超过 5 秒的证据窗口进行双人复核，确认起止时间覆盖完整动作，而不是
   只标一个瞬间。
4. 同一对象多次出现时，应标出所有可以支持答案的窗口，或在问题中明确“第一次、
   最后一次、拿起之前”等限定词。

### 6.2 建议改写或删除的题型

- `where did I pick the object from?`：`the object` 没有先行对象，应改成明确物体名。
- `Where was the drill before I picked it up?`：现有选项是工具名称而不是地点，
  问题语义与答案类型不一致，应改问题或重做四个地点选项。
- `what color as the screw drill?`：存在语法错误和物体名称歧义，建议改成
  `What color was the cordless drill?`。
- `What papers did I read?`：视频中存在多次翻纸/读纸行为，应明确哪次行为或补充
  全部可接受时间窗口。
- 自动规则在开发集标出 3 个、测试集标出 19 个含 `object/item/it/this/that`
  等模糊指代的问题。这些题应逐题检查上下文是否足够。

### 6.3 应增加的场景

- 同一物体经历“出现—拿起—移动—放下—再次拿起”的完整状态链，用于
  first/last/before/after 问题。
- 同一动作发生 3 次以上的计数题，并标注每次独立证据窗口。
- 跨 30 秒边界的动作以及遮挡、快速手部动作、低照度场景。
- 只靠语音能回答、只靠视觉能回答、视听联合才能回答的三类对照题。
- 连续 2 小时以上、最好跨日的视频会话，才能验证 hour/day 分层检索。
- 明确的否定场景，例如“是否关门”“是否拿走物体”，并给出支持“未发生”的观察
  范围或设计可核验的状态终点。
- 每类问题至少建立类型标签：object location、state change、first/last、count、
  visual attribute、audio recall、text reading，便于分层报告误差。

## 7. 数据划分问题

测试集 A/B/C/D 答案分布为 32/39/40/38，较均衡；开发集为 1/6/8/5，A 选项
明显偏少。20 题开发集适合快速调试，但不适合稳定比较 5–10 个百分点的差异。
建议把开发集扩到至少 50–80 题，并按问题类型、证据长度和视频场景分层抽样。

开发集和测试集 video_id 已分离，但还应检查是否来自同一 Ego4D 原始长视频、同一
拍摄者或高度相似场景；若是，应按原始长视频/拍摄者做 group split，避免场景泄漏。
`ambiguity_dev.json` 和 `ambiguity_test.json` 应单独作为澄清对话评测，不要混入
普通选择题准确率。

## 8. 下一轮推荐配置

建议保留两条清晰路线：

1. **M2 论文主配置**：30 秒 clip、8 帧建库、问题同义词扩展、day→hour→Top-3、
   固定 Qwen 回答器。它是可解释、成本较低的 EgoLife-style 基线。
2. **M2+ 项目优化配置**：16 帧建库、Top-3 30 秒主检索、片段内 6 秒证据、
   object/event/state 链和时间多样性。它目前有最高开发集证据召回 55%。

在没有 ASR 和事件 ID 前，不建议继续堆叠 query rewriter 或扩大 Top-K。优先把
缺失的信息写进记忆，再优化排序。

## 9. 可复现入口

```powershell
python scripts/audit_groundvqa_data.py `
  --dev-json data/qaego4d/dev/groundvqa-c4-short-dev-20.json `
  --test-json data/qaego4d/test/groundvqa-c4-short-test-150.json `
  --output-dir results/groundvqa/data_audit

python scripts/build_groundvqa_manifest.py `
  --qa-json data/qaego4d/dev/groundvqa-c4-short-dev-20.json `
  --split dev --representative-frames 8 `
  --output results/groundvqa/dev/clip_manifest.jsonl

python scripts/caption_groundvqa_memory.py `
  --qa-json data/qaego4d/dev/groundvqa-c4-short-dev-20.json `
  --manifest results/groundvqa/dev/clip_manifest.jsonl `
  --transcript-dir data/qaego4d/dev/transcripts `
  --output-dir results/groundvqa/dev/memory_qwen `
  --provider openrouter --model qwen/qwen3-vl-8b-instruct

python scripts/evaluate_groundvqa_ac.py `
  --qa-json data/qaego4d/dev/groundvqa-c4-short-dev-20.json `
  --memory-dir results/groundvqa/dev/memory_qwen `
  --output-dir results/groundvqa/dev/evaluation `
  --split dev --methods M0,M1,M2_flat,M2,M2+

python -m pytest -q
```

当前单元测试结果：28 passed。测试集只完成数据审计与 30 秒 manifest，不使用答案
调参；正式最终评测应在开发策略冻结、API 预算充足后一次性运行。
