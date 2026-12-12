# M2-Official 运行说明

[本轮报告](../reports/M2_OFFICIAL_DEV.md) · [官方代码](https://github.com/EvolvingLMMs-Lab/EgoLife/tree/7a97157908757cc898c26835b718653055ecc5f5) · [EgoGPT 权重](https://huggingface.co/lmms-lab/EgoGPT-7b-EgoIT-EgoLife)

## 本地复核

从组仓库根目录运行。先用 `python scripts/compare_official_egorag.py` 读取已提交的预测，生成 CSV 和图，不需要密钥或原视频。运行 `python -m pytest -q` 检查时间隔离、分层回退、候选去重和证据卡对照。原始开发集 JSON 的 SHA-256 为 `49d008768fc145610ed3076de5b041bea094a7745038196c5e57186e5a9a6e75`，v3 clip_memory.jsonl 为 `7f9771f36236a53127c2b686e407b952f725e35decf5375a9213376d3c328b63`。换行格式不同可能改变校验值。

下列命令以 Bash 为例，源码版本必须固定。EgoRAG 和 EgoGPT 使用两个 Python 环境，避免 Torch、timm 和 transformers 版本冲突。

```bash
git clone https://github.com/EvolvingLMMs-Lab/EgoLife.git ../EgoLife
git -C ../EgoLife checkout 7a97157908757cc898c26835b718653055ecc5f5
python3.10 -m venv .venv-official
source .venv-official/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-official.txt
python -m pytest -q
```

本机 PowerShell 已有 `.venv-official`。开发集视频须按 JSON 相对路径存在。只在本机进程设置 SILICONFLOW_API_KEY，无需修改任何配置文件。默认不读 .env，第三方模型只访问硅基流动。首次启动还要下载开源 OpenCLIP 权重。上游源码在临时目录时，可改用上面固定版本的本地克隆。

```powershell
$env:SILICONFLOW_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'SiliconFlow' -AsSecureString)).Password
$python = '.\.venv-official\Scripts\python.exe'
$common = @('--egorag-root','..\EgoLife\EgoRAG','--dev','..\..\data\qaego4d\dev\groundvqa-c4-short-dev-20.json','--workers','5')
& $python scripts/evaluate_official_egorag.py @common --output .official-cache/main
Remove-Item Env:SILICONFLOW_API_KEY
```

已缓存所有对应请求时，文本实验可附加 `--offline`。空缓存会直接失败，没有本地答案替代。命令行仅接受 20 个独立开发题 ID。默认不覆盖仓库里的历史结果。所有分组都保持 v3 的 41 段记忆，使用以下参数分别运行，每次请指定单独的 `--output`。

|存档目录（results/groundvqa/dev 下）|额外参数|
|---|---|
|official|默认，或 `--units sentence clip --modes cards`|
|official_bypass|`--units clip --modes bypass`|
|official_full|`--units clip --modes full`|
|official_question|`--units question --modes full`|
|official_search|`--units question expanded multi image fusion --retrieval-only`|
|official_visual|`--units clip --modes visual --models Qwen/Qwen3-VL-8B-Instruct`|
|official_rerank|`--units rerank --modes full`|
|official_controls|`--units rerank --modes prior rotate --models deepseek-ai/DeepSeek-V3.2`|

visual 使用项目原有答题器，可传 `--visual-cache` 指向本机旧版同数据缓存。其余请求按模型与提示词缓存。prior 和 rotate 在同次实验共享检索，prior 在构造最终模型输入前清空证据，不向最终模型提供检索结果。rotate 将 BCDA 选项展示为 ABCD，保存的 predicted 已映射回原字母，raw 保留原响应。相同模型名在提供商更新后可能发生变化。

## 租卡阶段只生成新字幕

**此部分没有在 CUDA 上验证。** 本机已用 `--check-media` 完成 41 段真实解码。推荐 Linux、Python 3.10、单张 NVIDIA 卡。以下在学校机房或租卡机器执行，不需要硅基流动密钥。只使用有权在该环境处理的源视频。先将开发集三段 MP4 放入同一目录，文件名为 dev_1.mp4 至 dev_3.mp4。无需传题目和答案。先执行上面的固定版本克隆。

```bash
conda create -n egogpt-c4 python=3.10 -y
conda activate egogpt-c4
python -m pip install --upgrade pip
python -m pip install -e '../EgoLife/EgoGPT[train]' 'numpy<2' 'opencv-python<4.12' 'huggingface-hub<1' 'openai==1.109.0' 'azure-ai-inference==1.0.0b9' PyYAML librosa imageio-ffmpeg
python -m pip install flash-attn --no-build-isolation
python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -c "import whisper; whisper.load_model('large-v3',device='cpu')"
export VIDEOS=/path/to/dev/videos
python scripts/build_egogpt_memory.py --egolife ../EgoLife --videos "$VIDEOS" --check-media
python scripts/build_egogpt_memory.py --egolife ../EgoLife --videos "$VIDEOS" --limit 1
python scripts/build_egogpt_memory.py --egolife ../EgoLife --videos "$VIDEOS"
```

模型配置依赖 Whisper large-v3 和 SigLIP。脚本默认查找 `~/.cache/whisper/large-v3.pt`，可传 `--whisper-path` 指向官方权重。预先下载的 EgoGPT 可用 `--checkpoint` 指定。FlashAttention 需匹配 CUDA、PyTorch 和编译环境，安装问题参见[上游说明](https://github.com/EvolvingLMMs-Lab/EgoLife/tree/7a97157908757cc898c26835b718653055ecc5f5/EgoGPT)。先核查 preview.jsonl 中字幕非空、帧数和时间戳正确，再跑完整批次。每片独立缓存，可断点续跑。

GPU 入口调用官方 EgoGPT.inference_video，同时替换 process_video。上游以 HHMMSSFF 计算帧号，却直接将同一整数乘以采样率截音频。本适配只接受当前数据的相对秒数和恒定帧率，按 [start,end) 约 1 FPS 取 RGB 帧，并用 FFmpeg 同步切出 16 kHz 单声道。无音轨片段用等长静音，写入 missing_audio，解码错误直接报错。保留原转写，去掉旧视觉字幕、结构化派生字段和旧帧索引。该入口不适用于未转换的绝对时钟多日 EgoLife 视频。

将生成的 `.official-cache/egogpt/clip_memory.jsonl` 拷回本地同一位置。恢复本机硅基流动环境变量和上面的 PowerShell 变量后运行下列命令。此时通过新字幕重建日记和向量库，其余条件与主配置相同。默认只给文字，不上传整段视频。不要把模型、视频、密钥、缓存或机器路径提交到 Git。

```powershell
& $python scripts/evaluate_official_egorag.py @common --memory .official-cache/egogpt/clip_memory.jsonl --units clip --modes cards --models Qwen/Qwen3-VL-8B-Instruct --output .official-cache/egogpt-eval
Remove-Item Env:SILICONFLOW_API_KEY
```

输出的 run.json 记录版本、建库和摘要调用。predictions.jsonl 每行记录模型、单位、范围、候选、帧 ID、答案和评分。帧 ID 需与 clip_id 联合解释。取证阶段只接收 PublicGroundVQAQuestion。ACService 可以通过 official_retriever 注入已绑定当前问题的 as_selection，visual 路径演示了接法。上游 last-time 分支与通用 Top-3 逻辑不同，本轮没有此类触发样本。
