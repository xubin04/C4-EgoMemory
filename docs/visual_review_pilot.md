# 视觉问答开发集验证

本次扩展独立于 M0、M1、M2 和 M2-Official。问答使用 M1 的 64 帧视觉输入，调用硅基流动 Qwen3-VL-8B-Instruct，不加载字幕或音轨。将下列命令从项目根目录运行。先安装项目依赖，需要调用模型时从本机环境读取 SILICONFLOW_API_KEY。请勿提交缓存或数据。

## 核查输入

```powershell
$archive = $env:C4_QA_ZIP
$videos = $env:C4_MEDIA_ROOT
$out = '.official-cache/visual_1214/metrics'
$cache = '.official-cache/visual_1214'
python scripts/prepare_visual_qa.py $archive $videos $out
```

该步骤读取四个指定 JSON，不执行压缩包里的程序。检查视频时长、同源路径、题目时间、选项与歧义配对。仅在副本修正已知的拼写、空格与不足一秒的片尾舍入问题。候选超时、含义重叠等问题保留在 checks.csv。输出目录相对于视频目录的位置决定 JSON 中的路径。审核完成前请勿把歧义集用于正式测试。

## 开发集实测

以下脚本只从传入压缩包读取 dev。每一行都可能调用收费 API。首次运行请使用空缓存目录，同一缓存仅可复用同一版视频和题库。保持运行顺序。

```powershell
python scripts/pilot_visual_review.py $archive "$videos/dev" $cache
python scripts/pilot_rephrase.py $archive "$videos/dev" $cache
python scripts/pilot_count_events.py $archive "$videos/dev" $cache
python scripts/pilot_count_compact.py $archive "$videos/dev" $cache
python scripts/pilot_count_window.py $archive "$videos/dev" $cache
python scripts/pilot_count_units.py $archive "$videos/dev" $cache
python scripts/score_visual_review.py $archive "$videos/dev" $cache $out
python -m pytest -q
```

## 实验边界

- 第一轮只给模型公开题干和提问前的画面，选择题还提供四个选项。澄清判断使用 24 帧。候选列表、预设追问、配对标识、答案、证据窗口不进入模型。
- 追问实验把预设回复作为模拟用户消息。先跑全部题直接回答，再对所有题进行追加消息对照。门控组只对需要追问的题改写，意图变化明显时回退到原问题加回复。明确题单独评价。手写门控规则看过开发样例，只适合探索。
- 计数先比较全历史和最近 45 秒相同 64 帧预算。计数单位提示同时更换了输出格式，属于探索方案。另用 56 帧粗定位，最长 55 秒连续区间和最近 45 秒两种范围试验事件列表。多帧不等于多次事件。无可核查事件、引用无效或不能唯一匹配选项时要复核。0 条确认记录不能解读为画面中有 0 个目标。
- 不直接混合主集、歧义题与明确题的成绩。正式集建议新增 source_question_id，按视频和题目 ID 建立关联，问题和选项重写时保留独立 choice_id。拒绝额外提供未来候选。
