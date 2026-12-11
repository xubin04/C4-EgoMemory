# EgoMemory A+C：EgoLife / EgoRAG 结果说明

## 1. 结论

项目完成了 EgoLife方法主链路：原生 30 秒 clip、Qwen3-VL 连续视觉-音频描述、

小时/日层级记忆、日→小时→Top-3 clip 的粗到细检索、带时间戳和帧 ID 的证据包，

以及统一的Qwen3-VL 最终回答器。旧 M0、M1、BM25、6 秒观察、绝对时间轴、缓

存重试、object/event ID 和历史结果均保留。

最终实际跑完 137/137 个 MP4 clip，没有虚构实验数据。10 题小样本上：M2 的
答案准确率 40%、Evidence Recall@3 为 60%；M2+ 的召回提高到 70%，但准确率
降到 30%。M1 也达到 40% 准确率，但每题约 19.80 秒和 19,551 token；M2 约
5.44 秒和 9,427 token，明显更高效。

![准确率与检索召回](../results/egorag/evaluation/accuracy_retrieval_comparison.png)

![端到端延迟](../results/egorag/evaluation/latency_comparison.png)

![查询 token 成本](../results/egorag/evaluation/query_token_comparison.png)

## 2. 与论文和官方实现的对应关系

论文要求 EgoGPT 对每个 30 秒 clip 做连续视觉-音频描述；EgoRAG 把描述汇总为
小时和日级记忆，查询时先定位日和小时，再在窗口内选 Top-3 clip。论文实验的
最终设置采用文本相似度 Top-3。本项目对应实现如下：

| EgoLife 组件                 | 本项目实现                                                               |
| ---------------------------- | ------------------------------------------------------------------------ |
| EgoGPT 30 秒 caption         | Qwen3-VL-8B-Instruct，3 个代表帧 + 对齐原 transcript                     |
| clip memory                  | `clip_memory.jsonl`，保留视觉 caption、原 transcript、结构化观察和溯源 |
| 小时/日摘要                  | Qwen map-reduce：约 5–8 分钟 chunk → 小时 → 日                        |
| 日→小时定位                 | 查询时间截止后，对安全摘要逐级文本检索                                   |
| Top-3 clip                   | visual / transcript / structured 三字段 BM25 归一化融合                  |
| evidence verifier / answerer | 所有方法共用同一 Qwen3-VL 模型和提示词                                   |
| 可选事件推理                 | 独立 M2+，不混入原版 M2                                                  |

这里明确只把 Qwen3-VL 称为 EgoGPT-style substitute，不声称复现论文微调后的
EgoGPT。

## 3. A 模块结果：30 秒 clip 索引

- 源 MP4：137 个。
- 生成检索 clip：137 个。
- 视频总时长：4,097.6 秒，约 1.138 小时。
- 开始/结束绝对时钟：40,182.08–44,280.00 秒。
- 检出的真实时间缺口：1 个，共 0.32 秒。
- clip 不跨源 MP4，不填补缺口；短源视频保持真实短时长。
- 每条含 `clip_id`、`video_id`、`date`、`hour`、`start_time`、
  `end_time`、`video_path`、代表帧时间和稳定 frame ID。

清单见 `results/egorag/clip_manifest.jsonl`。

## 4. 记忆构建结果

### 4.1 全量 30 秒 caption

第一次并发构建 110/137 成功，27 条失败。失败根因不是视频损坏，而是模型偶尔
输出多个 JSON、JSON 在长度上限处截断，以及少量 API 超时。修复包括：

1. JSON 解析改为读取第一个完整对象；
2. caption 明确限制 250 词；
3. 最大输出从 1,200 提高到 2,200 token；
4. 失败缓存不视为成功，允许重试。

最终达到 137/137 成功，0 条缺失。

### 4.2 层级摘要

直接把整小时 caption 交给模型会导致逐段复述并触顶，说明“仅调大 token”不是
正确方案。最终改成 map-reduce：15 个 clip 一组生成 chunk 摘要，再生成 2 个
小时摘要，最后生成 1 个日摘要；强制小时 8 条、日 12 条短要点，并拒绝任何
`finish_reason=length` 的缓存。最终 13 次摘要调用均完整结束。

### 4.3 成本与存储

| 项目                       |                     实测值 |
| -------------------------- | -------------------------: |
| clip + 摘要输入 token      |                    462,979 |
| clip + 摘要输出 token      |                     35,938 |
| 总 ingestion token         |                    498,917 |
| 每视频小时 ingestion token |                    438,330 |
| 三个 memory JSONL 大小     | 712,683 bytes（约 696 KB） |

旧 B 的 6 秒抽样试验另外消耗 164,769 token，只覆盖 46 个窗口；该成本单独列示，
没有混入本次 30 秒 memory 的成本。

## 5. C 模块结果

| 方法              | 答案准确率 | Evidence Recall | 时间合法率 | 检索延迟 |  回答延迟 |    端到端 | token/题 |
| ----------------- | ---------: | --------------: | ---------: | -------: | --------: | --------: | -------: |
| M0 当前帧         |        10% |              0% |       100% |     0 ms |  2,874 ms |  2,874 ms |      598 |
| M1 64 帧长上下文  |        40% |             50% |       100% |     0 ms | 19,801 ms | 19,801 ms |   19,551 |
| M2 flat 30 秒消融 |        40% |             60% |       100% |    18 ms |  5,402 ms |  5,420 ms |    9,427 |
| M2 层级 EgoRAG    |        40% |             60% |       100% |    34 ms |  5,402 ms |  5,436 ms |    9,427 |
| M2+ 事件融合      |        30% |             70% |       100% |    33 ms | 10,830 ms | 10,863 ms |    9,920 |

### 5.1 应如何解读

- M2 与 M1 准确率相同，但 M2 端到端约快 3.6 倍，查询 token 约少 52%。
- M2 比 M1 多命中 1 道标注证据，说明 Top-3 记忆检索比 64 帧均匀采样更聚焦。
- M2+ 确实提升召回，但没有提升答案准确率；“检索到目标时间”不等于“证据含有
  足够的人名、归属或位置信息”。
- flat 与 hierarchy 完全相同不是层级算法无效：当前数据只有 DAY1、约 1.14 小时，
  且 `top_hours=2` 正好覆盖全部两个小时桶，层级无法缩小候选池。必须在多日数据
  上才可评估论文所强调的扩展性收益。

### 5.2 逐题主要问题

- Q1：原 M2 未命中；M2+ 的 first-aware 排序命中目标 clip，但目标视觉描述中
  “螺丝刀/最先使用者”信息仍不够明确，回答 UNKNOWN。
- Q2：黑色马克笔存在多段相似观察，目标 clip 未进入 Top-3；需要更稳定的
  object_id 和位置状态轨迹。
- Q3：目标时间已检索到，但人物/放置位置证据不足，模型错误回答 B。
- Q4：目标时间已检索到，但可见证据不足以从选项中确认负责人，模型保守输出
  UNKNOWN。
- Q5、Q7、Q8：检索和答案均正确，是当前链路的有效样例。
- Q6：目标 clip 已检索到，但“养花是谁的计划”依赖对话归属，视觉 caption 不能
  单独解决；需提高 speaker attribution。
- Q9：花束拆分过程跨多个 clip，人物身份在 caption 中不稳定，Top-3 未覆盖标注点。
- Q10：M2 答案正确但未命中单一标注点，说明问题可能存在多个可用证据片段；也
  提醒不能只用 point target 判断所有检索质量。

## 6. 数据不足与应如何修改

优先级从高到低：

1. **补齐 6 秒结构化观察。** 现有 B 只跑了 46 个抽样窗口，挂到 33/137 个
   30 秒 clip。完整 4,097.6 秒约需 683 个 6 秒窗口；object/event/state-change
   元数据不全直接限制 M2+。
2. **提高 30 秒视觉采样密度。** 当前每 clip 3 帧，快速工具操作很容易落在帧间；
   建议正式版至少 6 帧，关键动作段可用 1 FPS。增加帧数后必须做成本消融。
3. **补身份与说话人证据。** Q3/Q4/Q6/Q9 都依赖“谁”；需要稳定的人物 ID、
   speaker diarization 与视觉人物的保守绑定，而不是依赖衣服颜色。
4. **把 target_time 从单点改成证据区间/集合。** 跨 clip 事件应标注多个可接受
   interval，特别是 first/last/state-change 问题。
5. **增加多日场景。** 当前一日两小时桶无法验证日→小时层级检索。至少加入
   3–7 天、每天多个时段，并包含重复物体、跨日位置变化和习惯类问题。
6. **增加负例与相似干扰。** 同类 marker、flower、whiteboard 场景应同时出现，
   并标注对象延续关系，以检验 object state 而非关键词匹配。

建议新增场景：拿起→放下→移动同一物体；多人先后使用同一工具；跨房间移动；
跨天寻找；多次重复活动的 first/last/count；对话提出计划后由另一人执行；视觉
不可见但音频明确的事件。建议删除或修正：时间戳越界、目标点落在动作前后、
人物身份只凭服装、答案只能由人工背景知识推出的题。

## 7. 算法仍可优化的部分

1. 在不使用隐藏 `keywords` 的前提下，用 Qwen 做公开问题的 query rewrite，输出
   动作、对象、人名和时间约束；官方实现本身也有 re-querying 思路。
2. 当前字段级 BM25 已避免视觉 caption 稀释 transcript；下一步可增加论文一致的
   多语言文本 embedding 消融，但不能把系统改称通用 Dense RAG，也必须保留
   Top-3、层级时间窗口和证据验证链路。
3. M2+ 应在完整 event_id 覆盖后再评估。当前“召回升、准确率降”说明事件重排
   早于证据质量成熟，暂不应作为默认方法。
4. 对 first/last/count 使用“检索候选池→事件去重→时间排序→Top-3”，并把重复
   observation 合并成一张 evidence card，减少回答 token。
5. 对 query-time 所在的未完成小时/日，继续使用由截止前 clip 动态生成的安全摘要，
   不能读取静态完整日摘要；现有实现已经遵守这一点。

## 8. 可复现性与交付位置

- 迁移审计：`docs/AC_EGOLIFE_MIGRATION_PLAN.md`
- 30 秒清单：`results/egorag/clip_manifest.jsonl`
- 完整 memory：`results/egorag/memory_qwen/`
- 实验 CSV：`results/egorag/evaluation/metrics.csv`
- 逐题证据：`results/egorag/evaluation/predictions.jsonl`
- 成本：`results/egorag/evaluation/cost_metrics.json`
- 三张图：`results/egorag/evaluation/*.png`
- 统一入口：`src/egomemory/ac_service.py`
- 单元测试：`tests/test_clip_index.py`、`tests/test_egorag_hierarchy.py`

最终回归：20 tests passed。
