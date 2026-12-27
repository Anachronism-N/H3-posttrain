# MotionScript 4.2 · 从原姿态生成英文动作表

本目录将原始姿态提取、空间关系、连续动作与并行区间的核心代码整理成独立 CPU 入口。输入是已有的 16 fps、81 帧、704×1280、DWPose 134 点缓存。需要原数据集的 ID、split、video_sha256、joint_layout 等元数据。全程不调用推理服务。

在仓库根目录使用 Python 3.10+ 和 NumPy。输出必须是新文件。指定目录时直接读取该目录下所有 NPZ，也可以传入多个 ID.npz 文件。

```bash
python -m experiments.dance_pe.ms42.build "$POSE" --out ms42.jsonl
python -m unittest experiments.dance_pe.ms42.test_build experiments.dance_pe.ms42.test_ms4
python -m unittest experiments.dance_pe.route_c.test_probe
```

`english_events` 是 [PE 读入的英文事件](../../../dance_pe/motion.py)。`events`、`extra`、`relations` 等保留数值、来源、时间和并行动作。历史格式中的 `ms_text` 是中文诊断记录，A/B 是检测器通道，不能当作画面方向。详见[字段说明](format.md)。PE 读取结构化字段后重建英文，不把诊断标签输入正文。

在有视频、模型服务与授权的环境中可接着运行以下命令。视频路径按 ID.mp4，姿态路径按 ID.npz，均须匹配 SHA-256。此步会调用模型。

```bash
python -m dance_pe.batch --ms ms42.jsonl --poses "$POSE" --videos "$VIDEO" \
  --out pilot32 --pe32 --workers 2 --limit 8
```

## 与当时全量包的差异

- 本入口从散装 NPZ 读取，pose_archive 记录实际 NPZ 文件名。原始数据包还含归档溯源信息、部分人工复核和无姿态事件时的补充观察。离线重建不擅自补回这些内容。仅支持标准 ms_fullvideo_pose2d_cache_v1 布局。
- 在 PE200 的 200 份姿态上，输出的英文列表逐条与当时 ms.json 相同，合计 11,669 个事件。此项只核对提取逻辑。没有重新跑全库，也没有重新评估动作准确率。
- [全量汇总](summary.json) 和 [原始事件抽样对照](reference.json) 为原实验结果。需要运行三项真实样例测试时，将 MS42_EXAMPLES 设为原包 examples 目录。没有样例时这三项自动跳过。
- [MS5 试验](../reports/ms5.md) 的 [增量候选和局部窗口](pilot_ms5.py) 与 [补帧对照](sampling.py) 只用于解释早期结果，原型中的 ranges 是 20 条对齐稿独立的区间格式。当前 PE 直接按 16 fps 读取视频。
