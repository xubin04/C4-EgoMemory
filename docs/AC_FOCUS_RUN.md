# C4 A+C 开发集复现

对应 [课程 C4](https://nlp-course-cuhksz.github.io/final-project.html?lang=zh-CN#C4) 的记忆比较。研究问题是固定视觉模型和最多 64 帧后，如何在检索压缩时保留可验证的历史证据。参照 [EgoLife 第 5 节](https://arxiv.org/html/2503.03803v3#S5) 的 30 秒片段与 Top-3，加入本项目自己的读帧策略。未训练或复现 EgoGPT 权重。

## 输入与离线验证

从仓库根目录运行，Python 3.10 及以上。视频和题库请按原授权自行取得，保留压缩包中 dev 与 test 的目录结构。以下环境变量指向本机压缩包和含 dev/videos、test/videos 的媒体根目录。统一写入 Git 忽略目录。

```powershell
python -m pip install -e ".[dev]"
$work = ".official-cache/focus"
python scripts/prepare_visual_qa.py "$env:C4_QA_ZIP" "$env:C4_MEDIA_ROOT" "$work/input"
$dev = "$work/input/dev/groundvqa-c4-short-dev-20.json"
python scripts/evaluate_focus.py $dev
python scripts/replay_focus.py $dev --decode --out "$work/replay"
python -m pytest -q
```

准备脚本做结构审计并生成可用的相对视频路径。仅在副本上处理拼写和取整问题。已有同版清洗后开发 JSON 及视频时，可直接从第三条开始设置 $dev。主实验仅对 dev 评分。可设置 EGORAG_TEST_ROOT 指向固定版本的 EgoLife/EgoRAG 目录，并使用已安装上游依赖的环境运行完整测试。

- 默认 evaluate_focus 仅验证输入，不请求 API。replay_focus 离线比较取帧和历史回答。省略 --decode 可快速检查计划时间，不能将其称为实际解码结果。加上 --decode 时逐帧读取 OpenCV 返回的显示时间，同一题同一策略按显示时刻去重。未落盘任何画面。
- routes.json 是这次开发集的固定检索输入。以公开视频标识、时间、题干、选项的 SHA-256 校验输入。spans 是原问题检索候选经文字重排后的前三段，initial 是相同范围中重排前的前三段。只保留起止秒数和查询阶段已有的检索 token。它不包含标签、原文、媒体地址、请求 ID、检索摘要或模型回复。
- choices.csv 只含开发序号、方法、旧模型给出的选项和用量，仅用于缓存重放。回放前选择方法，最后才接入评分标签。评分输出不参与推理。换题、视频或时间后不得沿用开发缓存。视频文件内容不在题目摘要内，替换媒体要用新缓存并重新检索。
- 这些固定输入可复现从检索结果到抽帧和缓存判分的部分。重新生成检索需要授权视频、B 提供的同源记忆、在提问时刻截断的尾段描述、上游代码与模型调用，见 [M2-Official 说明](M2_OFFICIAL_RUN.md)。不要把开发轨迹复用给正式题。

## 接口与方法

ACService.select_evidence(query_time, question, memory_mode, query_date="DAY1") 沿用官方回调或已有分层检索器。新策略用于一条同源视频时间线，不对跨日时间进行取模。同一天不等于允许跨视频。原有 M0、M1、M2、M2+、M2-Official 保持原名。

- M2-Frames 仅在重排选中的三段并集按时间取帧。
- M2-Focus 在单个连续源中，可见历史至多 90 秒时复用 M1，跳过检索。更长时分配 16 帧回看全部历史、16 帧覆盖最近 30 秒、32 帧取自重排片段前后各延伸 6 秒的并集。计数题按 16、32、16 分配，并将最近窗口延长至 60 秒。所选帧按时间排序去重。
- M2-Dual 用初排前三段代替上述全局 16 帧，其他分配不变。需要官方 rerank 路径的 initial_spans，缺失时拒绝冒充双路检索。两个来源可能涉及多于 3 个片段。不得称为原版 Top-3。
- M2-Budget 是单独的成本路由实验。短历史取 M1，长历史返回原检索 bundle。调用方按是否有 evidence_bundle 分别绑定 M1 视觉答题器或原重排 full 文本答题器。本次直接重放旧回答。M2-short-grounded 是同一分流规则改为旧 grounded 视觉分支的对照。
- 新视觉方法的 point_timestamps 才是答题器实际使用的取帧计划。source_bundle 只追溯检索来源，trace.visual_frames 给出编号与请求时刻，不能把未输入的文字或整段区间算作有效视觉命中。服务不会读取正确选项、标注窗、隐藏标签。原始标签只在数据准备和评分层使用。

## 需授权的真实模型调用

```powershell
python scripts/evaluate_focus.py $dev --run --workers 2 --out "$work/live"
```

只从本机 SILICONFLOW_API_KEY 环境变量取令牌。显式加 --run 后会先检查鉴权，再把抽中的历史帧、公开题干和选项发给硅基流动。请仅使用允许第三方推理的素材。四选一共用 Qwen/Qwen3-VL-8B-Instruct、相同提示词与缓存。M0、M1 和三种视觉方法应共生成 100 条记录。仅完整运行才输出 summary.csv。answer_ms 是原始成功请求时延，run_ms 含本次读帧和缓存路径，二者均不代表从新建库到回答的总时延。查询 token 分开记录历史检索和本次答题，短历史直读不收取检索 token。建库费用另计。

## 隐私与发布范围

视频来自授权的 Ego4D 第一人称素材，可能包含记录者、旁人、家庭空间或文件。原视频、截图、人脸、个人文本、完整问答、模型解释、音轨、用户路径和私有缓存不包含在本次发布内。新版本只发布源码、合成测试、匿名选项与时间间隔、聚合统计和图表。此前成员独立上传的文件没有在本轮重发或删除。任何后续课堂演示使用的真实画面仍需依授权检查并遮挡人脸、屏幕与可识别资料。不要提交 .official-cache 下的文件。
