# 第二阶段实验 · 编舞固定后，视频能否跟随拍点改变？

第一阶段给出英文编舞。原型用 [SOL61 图文样本和独立拍点](../experiments/sol61_i2v/README.md) 代替在线规划器。H3 仅接收参考图和同一段原文，时钟干预只作用于目标视频 token 的时间位置。所有生成结果静音。真实部署时，拍点须来自本次规划的音乐，不能从目标舞蹈反推。

## 在计算节点运行

沿用仓库 H3 Ref2VA 环境和权重目录。DiffSynth-Studio 基底为 974cfa37f27ac55eba3b6d10efa21f876900572d，按仓库根目录说明应用补丁。确认 h3_video_only.py 的 UPSTREAM 或 PYTHONPATH 指向这份代码。FFmpeg 和 ffprobe 应在 PATH 中。以下命令在仓库根目录执行，BUNDLE 指向含 images、pairs.jsonl、index.jsonl、rhythm.jsonl 的可移植目录。权重根目录应有 transformer、video_vae、text_encoder 和 processor。

```bash
export BUNDLE=/data/m2d/bundle
export WEIGHTS=/models/H3/Ref2VA
python -m pytest -q tests/test_video_rsi.py tests/test_captionlab_sol61_i2v.py
python scripts_omnidance/exp/ms/h3_video_infer.py --self-test
python -m video_rsi.smoke
python -m video_rsi.rollout "$BUNDLE" plan --plan-only
python -m video_rsi.review plan
# 先用一个种子、一个样本，验证三路输出，再跑全组。每个输出目录须为新目录。
python -m video_rsi.rollout "$BUNDLE" pilot --limit 1 --seeds 42 --weights-root "$WEIGHTS"
python -m video_rsi.review pilot
python -m video_rsi.rollout "$BUNDLE" run36 --weights-root "$WEIGHTS"
python -m video_rsi.review run36
python -m video_rsi.evaluate run36 --scail /models/scail_pose
```

缓存阶段单独进程编码图片、文本，退出后才加载 DiT。条件缓存固定种子 42。每个样本使用 42、43、44、45 四个噪声种子，三种条件共享相同种子。50 步、CFG 1、shift 12、704×1280、124 帧、24 fps。小试和全组重叠的 3 条不应重复计入统计。

- native 保持 H3 原始时间坐标。
- beat 在拍点附近提高局部时间坐标的变化速率。用真实相邻拍间隔做线性相位，局部速率取 1 + 0.28 cos(2π phase)。积分后消除首尾漂移。按 H3 的 1、4、4、4、4 帧形状计算 37 个非均匀位置。此操作没有改变扩散步、文本、参考图坐标、空间坐标或输出帧率。
- half 将余弦反号，得到精确半拍相位对照。哪种方向有效仍须实测。两种方向都可能造成速度异常。

打开 run36/review.html 同步看三路结果。先盲评动作、卡点、自然度与身份保持，再显示映射。页面为静音和拍线，主观音乐性另用对应授权音频独立评审。scores.json 给出每个种子的成对差，负值也保留。先按样本聚合，再跨音乐统计。若两个方向都仅比原版肢体更抖、没有相位特异性，停止扩大试验。样本太少时只作机制诊断。

评分需要 SCAIL 下的 DWPoseProcess 与 pretrained_weights、CUDA ONNX Runtime 和 OpenCV。生成后从 RGB 重新检测姿态，按 16 fps 取开头 81 帧。缺失、低运动或低可见性返回空值。此时钟分数可能被镜头运动、抖动和肢体畸变利用。可选 --rgb 会将生成画面和动作发给百炼 qwen3.8-flash，须设置 DASHSCOPE_API_KEY。默认关闭。RGB 分数只用于排查，未接入自动偏好构造或 RL。

## 有界策略更新

本轮只更新节拍评分规则及下一轮的搜索参数。每代 Qwen3.8 Flash 根据开发集汇总与失败样本统计提 4 条规则，再用上代保留的参数生成 8 个变体。只执行受限数字权重、偏移和窗口，模型不执行代码。开发集最优者还须在校准集严格改进，否则原策略和变异参数一起保留。校准集会通过是否接收产生间接反馈。四轮后锁定规则，测试集仅用于评估。保留历代记录可回滚。没有更新生成器权重。

```bash
python -m video_rsi.extract timing /data/probe/pose_*.tar.sample
python -m video_rsi.evolve fit timing
python -m video_rsi.evolve report timing
python -m video_rsi.evolve extra timing
```

本地探针使用六个 tar 的各前 12 MiB，仅处理完整成员对。原名 pose_0001、pose_0040 为开发集，pose_0041、pose_0080 为校准集，含 pilot 和 supp 的两个分片为留出集。仅使用 train 来源，按文件名顺序去重原音频和原视频 SHA。此拆分仅用于小试，不保证人物和曲目完全隔离。正式实验要另建按歌曲、舞者隔离的生成视频集。输入目录请勿与其他实验混用。fit 只发送汇总数值，返回记录按请求哈希复用。

## 运行记录

| 检查 | 观察 |
|---|---|
| 694 条完整姿态和音乐配对 | 去重或缺哈希 99，运动或可用拍点不足 6，开发 236、校准 138、留出 215。没有人工确认音画对齐 |
| 原拍响应高于半拍的片段数 | 等权低速 98，开发集最优单通道 111，固定种子随机搜索 113，Qwen 规则 143。四轮只有第一轮通过 |
| 事后补充的强基线 | 等权加速度延后 1 帧为 140。与 Qwen 的差值按片段配对 bootstrap，95% 区间为 −3.3 到 +6.0 个百分点。随机搜索 100 个种子的平均为 57.7%，最好为 67.9% |
| 10 段原视频与三大段逆序 | 各段内部保持自然运动。单次出现计数两组均为 176/188。两次换序提问均支持且定位相差至多 4 帧时，原片稳定 86 项，其中 51 落在旧标注区间外扩 2 帧内。稳定项的相对顺序 10/10 更偏好原片，乘覆盖率后 9/10。旧标注来自相同模型，非人工真值 |
| 3 份真实 SOL61 与 3 段原片交叉 | 拆句动作分仅 1/3 正确配对唯一最高。保留全文、移除风格行并循环轮换选项后，0/3 得到一致选择。暂缓用它做训练奖励 |
| 运行范围 | 23 项单元测试与原 H3 7 项自检通过。两层随机小 H3 试验用真实打包及两步去噪，模拟 VAE 捕获末端 latent。相同种子重复 RMS 为 0，原版与正拍 0.00184，正拍与半拍 0.00278。未运行大权重生成、RL 或生成质量评估 |

独立核验原视频可用以下命令。需要显式配置百炼凭证，视频会发送至百炼。SOURCE 包含既有 captions.jsonl、media，VIDEOS 下按 ID 存放 MP4。

```bash
python -m video_rsi.rgb "$SOURCE" checks
python -m video_rsi.evolve controls "$BUNDLE" "$VIDEOS" checks
python -m video_rsi.evolve retrieve "$BUNDLE" "$VIDEOS" checks
```

论文应先验证固定编舞时的相位响应，再固定时钟、单独更改一个可见动作，测目标动作改变和其他动作保持。满足这两种干预后再测试生成器后训练。将有界策略搜索作为消融，与固定规则、等预算随机搜索、只运行首轮比较。现有结果不支持递归增益或生成质量提升。
