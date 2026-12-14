# 用官方 Jake 500 题运行 A+C

已有检索结果时，可以直接使用[视频取证与 EgoGPT 答题指南](EGOGPT_VIDEO_QA.md)。该入口可只下载三题命中的 9 个片段，另有不需要 API 的纯字幕配对对照。

[上游 EgoRAG](https://github.com/EvolvingLMMs-Lab/EgoLife/tree/7a97157908757cc898c26835b718653055ecc5f5/EgoRAG) · [固定数据版本](https://huggingface.co/datasets/lmms-lab/EgoLife/tree/143fb319be7aa5ae210c936bf4f0f3a86092afb0) · [论文](https://arxiv.org/abs/2503.03803) · [实验报告](../reports/EGOLIFEQA_JAKE.md)

以下从组仓库根目录运行。命令采用 Bash。Windows 也可直接使用下面各个 Python 入口。EgoGPT 在单独的环境运行，与检索环境的 PyTorch 版本不同。公开标注和模型生成的字幕存在不同目录，避免把人工字幕带入模型实验。

## 1　准备索引

```bash
git clone https://github.com/EvolvingLMMs-Lab/EgoLife.git ../EgoLife
git -C ../EgoLife checkout 7a97157908757cc898c26835b718653055ecc5f5
python3.10 -m venv .venv-official
source .venv-official/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-jake.txt
EGORAG_TEST_ROOT=../EgoLife/EgoRAG python -m pytest -q
python scripts/download_egolifeqa.py --prepare
python scripts/index_egolifeqa.py --prepared
python scripts/index_jake_cues.py
python scripts/index_egolifeqa.py --prepared --kind audio --encoder openclip
```

已存在正确版本的上游仓库时可以复用。首次运行需要下载模型文件。CPU 实验用 PyTorch 2.8.0，BGE 编码环境的 transformers 为 4.57.6，OpenCLIP 版本为 2.29.0。若在 GPU 上编码，安装适配 CUDA 的 PyTorch，并为索引脚本添加 `--device cuda`。BGE 编码器固定为[中文小模型](https://huggingface.co/BAAI/bge-small-zh-v1.5/tree/7999e1d3359715c523056ef9478215996d62a620)，查询加检索前缀，文档不加。

下载器只下载公开题目和 SRT、记录 MP4 清单，校验 151 个文件和清单的联合 SHA-256。原始 500 题 JSON 的 SHA-256 为 `688ae079f458132f13150711b7e099fbe4fdedd97f19f5a33bdebb7bfde74a52`。准备步骤将问题投影为 ID、时间、双语题干和英文四个选项。运行器只读公开问题、记忆和向量。评分程序单独读原始标注。结果仅包含 ID、检索时间、文件名、向量分数、预测选项和调用统计。

## 2　离线检索消融

默认初始路径为 `.official-cache/jake`。目录已被 Git 忽略。以下命令不调用 API，使用新目录保存实验，避免覆盖已提交的结果。

```bash
D=.official-cache/reproduce
for P in flat hierarchy cue mix
do
  python scripts/run_egolifeqa.py --offline --retrieval-only --policy "$P" --workers 3 --output "$D/$P"
done
python scripts/run_egolifeqa.py --offline --retrieval-only --policy hierarchy --kind audio --output "$D/audio_openclip"
python scripts/score_egolifeqa.py "$D/flat" "$D/hierarchy" "$D/cue" "$D/mix" "$D/audio_openclip"
```

|策略|运行路径|
|---|---|
|flat|对所有已结束的非空片段用上游 Chroma.custom_query 排序|
|hierarchy|按日、小时聚合最相关的三个片段，桶得分为 0.7 × 最大值 + 0.3 × 三者平均值。保留两天、三个小时，再用官方余弦检索取三段|
|cue|与 hierarchy 共用分层逻辑，用片段中得分最高的字幕句子向量代表片段|
|mix|用最佳句子向量与整段向量相加并归一化，按分层策略取三个不同片段|
|agent|为每个桶提取最相关的三个片段各前 130 字，交给原版 RagAgent.get_range 选择日和小时，再在范围内调用 Chroma.custom_query|
|paper3|官方改写提示词、日和小时选择、OpenCLIP 三段检索。包括最近一次问题在内，所有题均按同一三段规则取证|
|native|使用 OpenCLIP 矩阵，调用 RagAgent.query。普通问题采用上游改写提示词、日时路由和 Top-3。“last time”或“the last”触发上游 50 候选和 get_ids 的单段逻辑|
|prior|保持最终提示词，输入空证据字典，仅测题目与选项|

矩阵按原生片段建文档，检索时只向上游余弦函数提供符合查询时间的候选视图。不同于旧版开发集，这里没有为每个时间点新建一套持久化数据库。人工字幕的双流整段向量为归一化后的 2 × 全部字幕向量 + 视觉向量 + 转写向量。空流置零。搜索只用中文题干或英文题干，不向答案模型提供目标时间、历史问题的答案、分类、标注理由或命中标签。agent 与 native 使用按问题生成的摘要，并未复用论文的私有中间结果。出现空范围会回退并记录。最后一道评分关卡会拒绝任何跨越截止时间的片段。

## 3　本机硅基流动问答

只在可信本机输入密钥。下列命令会产生 API 用量，已缓存的相同请求可用 `--offline` 离线重放。不要对单一模型同时启动多个全量任务。若出现 TPM 限流，可将 `--min-interval` 增加到 2 或更高。缓存键包含请求内容和模型，调用失败可以原命令续跑。

```bash
read -rsp 'SiliconFlow key ' SILICONFLOW_API_KEY
export SILICONFLOW_API_KEY
D=.official-cache/reproduce
Q=Qwen/Qwen3-VL-8B-Instruct
DS=deepseek-ai/DeepSeek-V3.2
python scripts/run_egolifeqa.py --policy prior --model "$Q" --output "$D/prior_qwen"
python scripts/run_egolifeqa.py --policy agent --model "$Q" --min-interval 2 --output "$D/agent_qwen"
python scripts/run_egolifeqa.py --policy mix --model "$DS" --min-interval 0.8 --output "$D/mix_deepseek"
python scripts/run_egolifeqa.py --policy prior --model "$DS" --output "$D/prior_deepseek"
python scripts/run_egolifeqa.py --policy mix --model "$DS" --rotate 1 --output "$D/rotate_deepseek"
unset SILICONFLOW_API_KEY
python scripts/score_egolifeqa.py "$D/prior_qwen" "$D/agent_qwen" "$D/mix_deepseek" "$D/prior_deepseek" "$D/rotate_deepseek"
```

同一最终答题器内可以横向比较有无证据。agent 和 mix 同时改变了检索与模型，不能把两者差值完全归因于某个模型。为避免重复调用时的模型版本漂移，原始实验输出单独保存。按第 1 节准备好本地数据后，对已提交的结果运行 `python scripts/compare_egolifeqa.py` 可重画图表。针对上面十组新结果则使用 `python scripts/compare_egolifeqa.py --runs "$D"`。可用 `--limit 5` 先做小规模连通性检查。评分器仅接受完整且不重复的 500 个 ID，强制验证版本和时间范围。

## 4　租卡后用官方 EgoGPT 重新生成记忆

先完成[独立 EgoGPT 环境与 Whisper 权重准备](M2_OFFICIAL_RUN.md)。在持有数据使用权的机器准备官方 A1_JAKE 的七天 MP4。目录形式为 `$VIDEOS/A1_JAKE/DAY1/DAY1_A1_JAKE_11100000.mp4`。无需下载其他人的 MP4。机房只需组仓库的源码、上游仓库、模型权重、视频和准备好的 inventory.json 与 public.jsonl，无需上传 API 密钥和原始问答文件。

已有视频可以跳过下载。若需获取原视频，在装有 huggingface_hub 的环境中先确认磁盘空间和带宽，再按清单下载。下列命令会请求全部 6,266 个源文件。

```bash
export VIDEOS=/path/to/EgoLife
python - <<'PY'
import json, os
from pathlib import Path
from huggingface_hub import snapshot_download
manifest = json.loads(Path(".official-cache/jake/inventory.json").read_bytes())
snapshot_download(repo_id="lmms-lab/EgoLife", repo_type="dataset",
                  revision=manifest["version"], allow_patterns="A1_JAKE/DAY*/*.mp4",
                  local_dir=os.environ["VIDEOS"], max_workers=4)
missing = [s for s in manifest["videos"] if not (Path(os.environ["VIDEOS"]) / s).is_file()]
if missing:
    raise SystemExit(f"{len(missing)} missing videos")
PY
```

```bash
conda activate egogpt-c4
export VIDEOS=/path/to/EgoLife
python scripts/caption_jake_egogpt.py --videos "$VIDEOS" --check-media --limit 2
python scripts/caption_jake_egogpt.py --videos "$VIDEOS" --limit 1
python scripts/caption_jake_egogpt.py --videos "$VIDEOS"
python scripts/caption_jake_egogpt.py --merge
```

多卡可按进程使用 `CUDA_VISIBLE_DEVICES=0` 等，并传入 `--shards N --shard i`，其中 i 从 0 至 N−1。进程默认使用本机端口 12356+i，可通过 `--port-base` 更改。所有分片结束后只合并一次。每条结果保存输入视频哈希、实际帧号、绝对帧时间、音轨状态和模型名。缺片时合并会失败，禁止自动混用公开字幕。GPU 模型输出是英文的一体化视听描述。

将生成的 `.official-cache/jake-model` 拷回本地。仅重建模型索引并运行下列命令，保持官方标注目录不变。

```bash
source .venv-official/bin/activate
R=.official-cache/jake-model
python scripts/index_egolifeqa.py --prepared --root "$R" --encoder openclip
read -rsp 'SiliconFlow key ' SILICONFLOW_API_KEY
export SILICONFLOW_API_KEY
python scripts/build_jake_diary.py --root "$R"
python scripts/run_egolifeqa.py --root "$R" --policy native --diary --output "$R/native" --min-interval 2
unset SILICONFLOW_API_KEY
python scripts/score_egolifeqa.py --root "$R" --annotations .official-cache/jake "$R/native"
```

指定 `--diary` 时，采用官方的 10 分钟、小时、日三层提示词。当前日只取已完成小时，未完小时只取已完成的 10 分钟摘要与已结束原片段，不会读到当日未来事件。用 `scripts/build_jake_diary.py --root "$R" --limit 20` 可先做小批量验证，只生成 diary-preview.json。全量构建会消耗额外硅基流动配额，建议先检查小样本的摘要内容和 token。

将模型实验与论文表 5 比较前，应核查同一数据版本、字幕来源、人物个性化训练、改写和答题模型，以及上游针对最近一次问题的单段选择。当前脚本仍然用硅基流动承担语言模型调用。上游代码的 GPT 调用与论文表 7 固定的 EgoGPT 答题器也需分别说明。这里的 EgoGPT GPU 入口只负责生成视听描述。
