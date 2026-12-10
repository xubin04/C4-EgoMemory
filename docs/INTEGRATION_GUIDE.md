# B / D 同学接入指南

## 推荐协作方式

仓库保持私有，负责人邀请两位同学成为 collaborators。每位同学在独立 feature
branch 工作，通过 Pull Request 合并到 `main`，不要直接覆盖主分支。

## B 模块：记忆构建接口

B 同学负责生成或改进以下文件：

```text
results/egorag/memory_qwen/
  clip_memory.jsonl
  hour_summaries.jsonl
  day_summaries.jsonl
```

每条 clip 至少包含：

```json
{
  "clip_id": "A1_JAKE_DAY1_c0001",
  "video_id": "A1_JAKE_DAY1",
  "date": "DAY1",
  "hour": 11,
  "start_time": 40200.0,
  "end_time": 40230.0,
  "video_path": "data/A1_JAKE/DAY1/...mp4",
  "representative_frame_timestamps": [40200.08, 40215.0, 40229.92],
  "evidence_frames": [{"frame_id": "f0", "timestamp": 40200.08}],
  "visual_caption": "...",
  "transcript": "...",
  "structured_memory": "...",
  "object_ids": [],
  "event_ids": [],
  "state_changes": []
}
```

原则：结构化视觉记忆不能覆盖或删除原始 transcript；所有时间必须是绝对时钟秒；
clip 不得跨源 MP4；失败记录不能伪装为成功 caption。

建议分支：

```bash
git switch -c feature/b-memory
```

## D 模块：演示与前后端接口

D 同学优先调用：

```python
from egomemory.ac_service import ACService
```

统一模式为 `M0`、`M1`、`M2`、`M2+`。展示证据时使用返回值中的：

- `evidence`：可读时间区间；
- `evidence_bundle.clips[*].clip_id`；
- `video_path`、`start_time`、`end_time`；
- `evidence_frames`；
- `visual_caption` 与 `transcript`。

建议分支：

```bash
git switch -c feature/d-demo
```

## 合并顺序

1. B 先提交 memory schema 或数据更新 PR；
2. A+C 在 PR 中验证加载、时间截止与 Top-3 检索；
3. D 从更新后的 `main` rebase，再提交 UI PR；
4. 最后统一运行评测与演示烟测。

出现冲突时，不要用 `git push --force` 覆盖他人分支。先执行：

```bash
git fetch origin
git rebase origin/main
```

解决冲突、跑测试后使用 `git push --force-with-lease`，且只对自己的 feature branch。

