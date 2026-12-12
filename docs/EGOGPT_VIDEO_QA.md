# 用检索到的原始视频运行 EgoGPT 问答

本页对应 A+C 模块。先用三道题验证环境，确认模型能读视频、提取证据并输出选项后，再运行 500 题。未在 CUDA 上验证的阶段没有计入[上一轮正式结果](../reports/EGOLIFEQA_JAKE.md)。

## 需要区分的三种设置

[论文实验说明与表 7](https://arxiv.org/html/2503.03803v1)有两种答题设置。实验说明使用文本相似度、三个 30 秒片段、预存的 GPT-4o-mini 改写和 GPT-4o 最终回答，表 7 的字幕来源消融固定由个性化 EgoGPT 作答。[公开主程序](https://github.com/EvolvingLMMs-Lab/EgoLife/blob/7a97157908757cc898c26835b718653055ecc5f5/EgoRAG/main.py)默认抽取文本证据。[RagAgent](https://github.com/EvolvingLMMs-Lab/EgoLife/blob/7a97157908757cc898c26835b718653055ecc5f5/EgoRAG/egorag/agents/RagAgent.py)另有 video 分支，且会对部分“上一次”问题仅保留一个片段。

|开关|作用|
|---|---|
|`--policy native`|直接走上游 query，包括最近一次问题的 50 选 1|
|`--policy paper3`|对所有问题采用上游改写提示词、get_range、OpenCLIP、Chroma.custom_query，固定优先取窗口内前三段。窗口不足时补同一查询时刻之前的候选，记录 fallback|
|`--mode captions`|用已冻结的片段字幕和上游答题模板，经 EgoGPT 的文本生成路径作答|
|`--mode video`|逐段调用官方 extract_evidence 的 video 分支。每次调用 EgoGPT.inference_video 只读一段同步视听数据，返回证据卡交给 get_answer。没有有效卡时用完全相同的字幕提示词回退|

这里的逐段取证加文本汇总遵循公开实现的接口。每段单独读取，避免 Whisper 将三段拼在一起后截到前 30 秒。最终回答由同一份 EgoGPT 权重生成，模型收到过滤后的卡片或字幕。上游模型不会同时看到三段原始视频。改写和按日、小时选择继续在可信本机用硅基流动 Qwen 完成。因模型、提示词、上游特例与中间材料不同，实验只能称为方法对齐。

## 1　可信本机准备

从组仓库的 `ac/m2-official-egorag` 分支根目录执行。[基础指南](EGOLIFEQA_JAKE_RUN.md)第 1 节用于安装检索环境和准备数据。已有原始数据和相同索引可以复用。以下命令用 Bash。

```bash
source .venv-official/bin/activate
python scripts/download_egolifeqa.py --prepare
python scripts/index_egolifeqa.py --prepared --kind audio --encoder openclip
python scripts/answer_jake_egogpt.py --retrieval results/egolifeqa/videoqa_smoke --limit 3 --plan --output .official-cache/check-av
```

仓库中三题的检索产物可以直接使用，不需要密钥。若要重新查询这三题，在本机按[硅基流动设置](EGOLIFEQA_JAKE_RUN.md)准备环境变量后运行以下命令。

```bash
python scripts/run_egolifeqa.py --policy paper3 --kind audio --retrieval-only --limit 3 --workers 1 --output .official-cache/new-smoke
```

此处 audio 指**英文对话转写索引**，后面的 video 取证仍读取原始画面和声音。这三题是连通性检查，不能评估全量准确率。重新生成的检索可能改变候选，若采用新候选，则下面的 F 变量也要相应调整。

## 2　GPU 机器准备

GPU 端单独检出组仓库和上游仓库，将本机 `.official-cache/jake/` 下的 **inventory.json、public.jsonl、clips.jsonl** 按相同相对目录放入组仓库。不需要 API 缓存、密钥、原始 QA 标注或目标时间文件。运行脚本前进入组仓库根目录。

```bash
git clone https://github.com/EvolvingLMMs-Lab/EgoLife.git ../EgoLife
git -C ../EgoLife checkout 7a97157908757cc898c26835b718653055ecc5f5
conda create -n egogpt-c4 python=3.10 -y
conda activate egogpt-c4
python -m pip install --upgrade pip
export DS_BUILD_OPS=0
python -m pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2
python -m pip install -e '../EgoLife/EgoGPT[train]' -r requirements-egogpt.txt
python -m pip check
python -c "import torch, chromadb, whisper, decord, deepspeed; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0)); whisper.load_model('large-v3', device='cpu')"
```

推荐 Linux x86_64 和与上游 PyTorch 2.1.2 兼容的 CUDA 驱动。依赖文件已通过 Linux Python 3.10 解析。实际显存、速度与 CUDA 扩展兼容性需在目标机测量。默认权重固定为 [EgoGPT-7b-EgoIT-EgoLife](https://huggingface.co/lmms-lab/EgoGPT-7b-EgoIT-EgoLife/tree/6103a335329cca604a1cacc72c88e52fb4f23738)。首次加载还会用到 SigLIP 和 Whisper large-v3。预下载权重可传 `--checkpoint` 与 `--whisper-path`。本地自定义权重变更后请使用新目录，禁止沿用旧分片。

## 3　先试三题

```bash
F=results/egolifeqa/videoqa_smoke
OUT=.official-cache/av-smoke
export VIDEOS="$PWD/.official-cache/jake/videos"
qa_smoke() {
  python scripts/answer_jake_egogpt.py --retrieval "$F" --output "$OUT" --videos "$VIDEOS" "$@"
}
qa_smoke --limit 3 --fetch-selected
qa_smoke --limit 3 --check-media
qa_smoke --limit 1
qa_smoke --limit 3
qa_smoke --limit 3 --mode captions
```

已有 MP4 可以跳过下载。只在有权使用数据的机器执行。已提交的三题选中 9 个源文件，约 103 MB。检查命令在本机读出 257 帧、4,112,000 个 16 kHz 采样点。正常情况下每题生成一份分片，保存在 `$OUT/parts`。检查 predicted、strict_format、card_ids、caption_fallback、video_reads 和 answer_calls。若全部回退，应先检查证据生成格式，避免直接扩大批次。两种模式使用不同缓存键。预览不能合并为全量结果。

## 4　跑完整的配对实验

优先进行下面两种实验，每个实验分别固定候选比较字幕与视频取证。

|实验|R 对应的记忆库|F 对应的冻结检索|用途|
|---|---|---|---|
|公开字幕对照|.official-cache/jake|results/egolifeqa/jake/mix|直接使用已验证的 500 题候选，980 个不同 MP4，1,500 次视频取证|
|模型字幕对照|.official-cache/jake-model|.official-cache/jake-model/paper3|原始视频由 EgoGPT 生成字幕，按日时摘要检索，最接近拟复现设置|

先跑公开字幕时无需重建全部 6,263 段记忆。若做模型字幕实验，先按[基础指南第 4 节](EGOLIFEQA_JAKE_RUN.md)生成模型字幕，回本机建立 OpenCLIP 索引和完整三级摘要。在本机用硅基流动运行下列查询，命令会产生调用费用。

```bash
R=.official-cache/jake-model
python scripts/run_egolifeqa.py --root "$R" --policy paper3 --diary --retrieval-only --min-interval 2 --output "$R/paper3"
unset SILICONFLOW_API_KEY
```

将模型库的 inventory.json、public.jsonl、clips.jsonl、caption_config.json 和 paper3 目录中的 run.json、predictions.jsonl 拷到 GPU 机器。检索文件必须只含检索结果，已带答案的实验会被拒绝。云端无需硅基流动密钥。

在 GPU 机器选择一组 R、F 和独立输出目录。以下为公开字幕示例。模型字幕实验应同时替换 R、F 和 O。

```bash
R=.official-cache/jake
F=results/egolifeqa/jake/mix
O=.official-cache/egogpt-public
run_jake_qa() {
  python scripts/answer_jake_egogpt.py --root "$R" --retrieval "$F" --videos "$VIDEOS" --mode "$1" --output "$O/$1" "${@:2}"
}
run_jake_qa video --plan
run_jake_qa video --fetch-selected
for mode in captions video
do
  run_jake_qa "$mode" --limit 1 || exit 1
  run_jake_qa "$mode" || exit 1
  run_jake_qa "$mode" --merge || exit 1
done
```

可用多卡替换循环中间的全量生成命令。每张卡一个独立进程，必须在所有分片结束后再合并。例如两张卡并行执行视频模式。

```bash
CUDA_VISIBLE_DEVICES=0 run_jake_qa video --shards 2 --shard 0 & p0=$!
CUDA_VISIBLE_DEVICES=1 run_jake_qa video --shards 2 --shard 1 & p1=$!
wait "$p0" && wait "$p1" && run_jake_qa video --merge
```

## 5　回本机评分

把两个模式生成的 run.json 与 predictions.jsonl 放回本地相应输出目录。使用与检索完全一致的 R 和 O。评分需要第 1 节的检索环境及 R 下的原始索引元数据，公开字幕 mix 组需要 index_both.json。

```bash
source .venv-official/bin/activate
python scripts/score_egolifeqa.py --root "$R" --annotations .official-cache/jake "$O/captions" "$O/video" --paired-modes "$O/paired.csv"
```

- 各组 metrics.csv 记录准确率、严格时间命中、联合命中、有效卡题数和字幕回退题数。检索阶段的 fallback 与无卡时的 caption_fallback 含义不同。
- paired.csv 只接受同模型、同问题、同检索轨迹的两组结果，报告多少题由错变对、多少题由对变错。卡片组和回退组按实际运行结果分组，不能解释成随机分组实验。
- video_evidence_ms 统计解码和视频模型取证时间。summed_stages_ms 再加入成功的路由调用和最终生成耗时。它不含排队、重试、模型初始化等开销。avg_tokens 只含路由与最终文本生成，未计入视频模型内部的视听 token。完整建库成本需单独报告。
- 即使三题检查通过，也须确认 500 题全量输出、五类及四个时距分组和证据覆盖后再写正式成绩。
