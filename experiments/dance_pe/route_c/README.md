# 从已有姿态筛选可复核的 RL 动作指令

第一轮只回答两个问题。现有姿态能否补出旧日志没有的候选，候选能否在原片中逐条被确认。先固定 SOL61、姿态和原视频，不重写 caption，不启动视频 RL。本目录完成了第一个问题的初步试算，并为第二个问题生成了复核清单和提示词。

## 数据与口径

- 数据来自 [avagelion/dance-data 固定快照](https://huggingface.co/datasets/avagelion/dance-data/tree/a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d)。取 dwpose_pose_beats_tars/pose_0000.tar 前 24,000,000 字节内完整的前 227 个 pose.npz。按 ID 和视频 SHA256 对齐 train，有 1 个未匹配，2 个未通过原 caption gate，保留 224 个不同来源。和飞书 PE 样本没有重合。这是分片前缀样本，不能外推为全库比例。
- [原始事件提取](https://github.com/Anachronism-N/H3-posttrain/blob/5b66ce02c140de45f01a24d0f26ffbc77135c1af/scripts_omnidance/exp/ms/ms_pose2d_draft.py#L148-L183)里肩、髋主要用于尺度与参考系，踝参与膝角计算。直接写进文本的有双侧各两轴的腕位移、肘角、膝角共 8 条信号。按变化方向得到 16 类。详见 [SOL61 说明](https://huggingface.co/datasets/avagelion/dance-data/blob/a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d/sol61_captions/README.md)。
- 6 个原始包及各条元数据均经 SHA256 校验。224 份 NPZ 的 SHA256 与原始 manifest 一致，视频哈希字段也一致。均为 704×1280、81 帧、16 fps、134 点二维记录。10,758 条源事件共 16 种文字。未解码这批原视频，未检查 RGB 语义、姿态准确率或生成效果。

## 试算与局限

每个目标窗口连续 9 帧，首尾相差 0.5 秒。要求同一组点全程被跟踪、valid、有限、在画面内、原始分数至少 0.6，且双肩、双髋都满足条件。0.6 只是试算阈值，没有校准成正确率。211 段有至少一条连续的腕轨迹和双眼，143 段有双踝，124 段的双踝、两个大脚趾点和两个脚跟也满足条件。即便通过，模型仍可能在遮挡中预测了错误坐标。

候选另外要求身体近似直立，限制尺度的变化、跳点与明显反向。用窗口内肩中点到髋中点的距离中位数为尺度。首尾各三帧检查状态。

| 二维触发条件 | 窗口数 | 涉及片段 |
|---|---:|---:|
| 踝水平间距从 ≤0.48 增到 ≥1.00，排除交叉 | 29 | 23 |
| 踝水平间距从 ≥1.00 减到 ≤0.48，排除交叉 | 20 | 17 |
| 同一索引的腕从肩中点下方 ≥0.10 升到两眼上方 ≥0.10 | 3 | 3 |

双踝两项合计涉及 31 段，其中 9 段两种都有。全部 52 窗来自 34 段。窗口可以重叠，不能当成 52 个已验证且不重复的动作。9 帧规则偏向特定速度，下一轮可固定判断条件对比 9、13、17 帧，先复核本轮再改。腕索引连续无法保证追踪到同一只手，画面中的间距变化也可能来自转体、视角或镜头移动。无候选不代表静止。

## 节点上先做这一轮

1. 逐条读 review.jsonl。用 id 查找对应原始 MP4，核实视频 SHA256，解码原始 0–80 帧。按 frames 数组取 9 帧和前后最多各 4 帧的上下文，以原始帧号逐张标识，保持顺序。不向模型展示窗口猜测、姿态叠图、SOL61、文件名或方向。把 FIRST、LAST、TASK 填入 verify-window.txt，再交给 Qwen。批处理时保留 key 与模型的原始返回。编号从 0 开始，区间含端点。
2. 将结果同 windows.jsonl 比对。key 的末两位是该片段 windows 数组中的下标。ankle_gap_increases 对应 farther_apart，ankle_gap_decreases 对应 closer_together，wrist_below_shoulders_to_above_eyes 对应 low_to_high。返回缺字段、越界、unclear、other、方向冲突都不自动进入训练。腕候选还需确认对应同一次、同一腕。即便方向一致也可能共同误判。
3. 在这 52 窗上，先让人看原视频，独立评动作、方向、对象、时序是否成立，再揭示两种预测。加同片无候选窗口、反方向和相邻重复动作做对照。记录无法判断和拒答，确认候选组中未被 SOL61 覆盖的新增数，复核误接收和误拒绝。这批样本用于开发，调完后另取独立来源盲评。只有 3 条腕候选，暂不能据此评价腕类精度。
4. 对已确认动作记录 event_id、原片区间、动作含义、相对顺序。原文只提供候选位置，优先用 gestures 和源事件帧范围核对前后动作。无相同部位的原文也可以有独立事件。如果顺序无法确定，保留证据，暂不并入长句。手腕的画面方向和人体解剖侧分开处理。
5. 先用固定英文句式生成少量独立指令，或从已核实事件重建短段。原文中的动作、共指、方向和时序也要验收。若原文有疑点，去掉可疑子句或整条跳过。保留原始 SOL61 作为对照。LLM 润色放最后，回读时逐条检查是否加了动作、改了对象、次数或先后。
6. 原片时间服务于查证。只给图文时，奖励只判断提供给生成器的动作、方向、对象和相对顺序。生成视频独立测量，重复动作逐次匹配，允许未指定的自然动作。遮挡或裁剪不能赚分，报告可判率与固定目标数下的命中率。评分器本身用错向、错序、漏做、重复动作错位、同视频正确指令等对照先校验。节拍条件和节奏奖励另做。

## 复算

Python 3.10 以上，依赖 NumPy。DATA 指向上述 HF 快照的本地目录。输出文件要求是新文件。脚本只读离线姿态和元数据，无推理和联网。

```bash
python -m unittest -v test_probe
mkdir -p run
python probe.py "$DATA/dwpose_pose_beats_tars/pose_0000.tar" \
  "$DATA/sol61_captions/train_captions.jsonl" run/windows.jsonl > run/summary.json
python review_list.py run/windows.jsonl run/review.jsonl
python check_sources.py run/windows.jsonl \
  "$DATA/manifests/original_MS_221887_source_manifest.jsonl" \
  "$DATA/raw_motionscript_packs" > run/source_check.json
```

原始包哈希对应的 6 个 tar 可根据 manifest 中匹配 ID 的 original_metadata_archive_sha256 选取。probe.py 默认取前 227 份，传 --limit 0 才处理整个分片。当前输入约定限于此版数据。脚本输出全部保留 training_eligible=false。verify-window.txt 是待试的提示词，本目录没有调用模型或修改已有训练数据。
