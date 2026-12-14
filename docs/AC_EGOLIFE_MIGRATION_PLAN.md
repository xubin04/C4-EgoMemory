# A+C EgoLife 最小迁移方案

## 审计结论

现有实现已经具备需要保留的底座：`VideoTimeline` 负责绝对时钟与跨文件定位，
`select_m0`/`select_m1` 是课程基线，`BM25Retriever` 在检索前执行
`end_time <= query_time` 过滤，B 模块用 6 秒窗口生成结构化视觉记忆并附加
`object_id`/`event_id`，`VisionLanguageClient` 已有 Qwen3-VL 调用、重试和缓存所需元数据。

当前与 EgoLife 的主要差距只有一条主链路：M2 直接在 6 秒观察上做扁平 BM25，
没有原生 30 秒 clip、日/小时摘要、粗到细时间定位、Top-3 clip 证据包和统一的
证据溯源。

## 现有函数到 EgoLife 架构的映射

| 现有函数/类 | 迁移后职责 | 处理方式 |
|---|---|---|
| `parse_clock` / `format_clock` | HHMMSScc 与绝对秒转换 | 保留 |
| `VideoTimeline._probe` | 读取源 MP4 边界和真实时长 | 保留 |
| `VideoTimeline.locate/read_frame` | 按绝对时间回看原视频证据 | 保留 |
| `VideoTimeline.sample_uniform` | M1 长上下文均匀采样 | 保留 |
| `VideoTimeline.frame_manifest` | 可选 2 秒/6 秒细粒度观察 | 保留，不作为 M2 主检索单元 |
| `parse_srt/load_egolife_cues` | 原始语音与动作转录 | 保留并写入 clip memory |
| `build_observations` | 旧 6 秒字幕代理观察 | 保留为兼容/消融 |
| `MemoryBuilder.windows_for_timeline` | B 的 6 秒结构化观察 | 保留为细粒度证据 |
| `MemoryBuilder.build` | Qwen3-VL 结构化视觉观察 | 保留，不声称复现 EgoGPT |
| `associate_records` | M2+ 对象/事件关联输入 | 保留 |
| `BM25Retriever.search` | 文本相似度与旧扁平基线 | 保留并复用于层级各级候选排序 |
| `select_m0` | M0 当前帧 | 保留 |
| `select_m1` | M1 均匀长上下文 | 保留 |
| `select_m2` | 旧扁平 6 秒 BM25 | 保留为兼容回退/flat ablation |
| `ACService.select_evidence` | M0/M1/M2/M2+ 统一路由 | 兼容扩展 |
| `ACService.answer` | 统一回答入口与延迟记录 | 兼容扩展 |
| `group_contiguous_records` | 旧 episode 消融 | 保留 |

## B 接口

A+C 只读取以下 JSONL，不修改 B 的原始 6 秒记忆：

- `clip_memory.jsonl`：30 秒 clip 的视觉描述、原始 transcript、时间、源视频、证据帧，
  以及可选 `object_ids`、`event_ids`、`state_changes`。
- `hour_summaries.jsonl`：小时摘要及其 `child_clip_ids`。
- `day_summaries.jsonl`：日摘要及其 `child_hour_ids`。

加载器兼容 B 当前的 `memory_linked.jsonl`，可把重叠的 6 秒观察挂到 30 秒 clip；
它不会用结构化视觉字段覆盖或删除原 transcript。

## 增量变更清单

新增：

- `src/egomemory/clip_index.py`
- `src/egomemory/memory_bank.py`
- `src/egomemory/memory_bank_builder.py`
- `src/egomemory/egorag.py`
- `scripts/build_clip_manifest.py`
- `scripts/build_hierarchical_memory.py`
- `scripts/evaluate_egorag_ac.py`
- `tests/test_clip_index.py`
- `tests/test_egorag_hierarchy.py`

兼容性修改：

- `src/egomemory/strategies.py`
- `src/egomemory/ac_service.py`
- `README.md`
- `PROJECT_CONTEXT.md`

保持不变：

- `src/egomemory/time_utils.py`
- `src/egomemory/video_reader.py`
- `src/egomemory/srt_memory.py`
- `src/egomemory/retrieval.py`
- `src/egomemory/memory_builder.py`
- `src/egomemory/association.py`
- `src/egomemory/vlm_client.py`
- 现有 scripts、tests、results 与 deliverables

## 迁移顺序

1. 从源 MP4 边界生成不跨文件、不填补时间缺口的 30 秒清单。
2. 加入三层 memory bank 数据契约及 B 适配器。
3. 实现日→小时→窗口内 Top-3 clip 的文本相似度检索。
4. 生成包含描述、原 transcript、绝对时间、源路径和帧 ID 的证据包。
5. 在 `ACService` 中启用 M2，并把事件融合限定为额外的 M2+。
6. 加入时间截止与层级收窄单元测试，再运行可复现实验与消融。

