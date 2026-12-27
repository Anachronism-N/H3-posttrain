# MotionScript → 16 fps 视觉复核 → 英文编舞

[PE200 运行记录](pe200.md) · [用量及规模](pe200.json)

本分支恢复当时对 200 条英文编舞的两项处理。可选局部复核无法获得时保留标记，必需的全片观察失败仍会停止。长批次辅助翻译的编号未对齐时按区间拆分。英文生成模型和提示词沿用原分支。

这是第二篇 M2D 的离线 caption post-editing 流程。上游是完整的 MS4.2 记录、DWPose 和同一片段的视频。所有视觉、英文编辑和可选翻译共用同一 Qwen3.8 Flash 服务。输出不需要预生成 H 或 I 稿，无需 TIM。输入不含音频，过程不按 RL 需要筛样本。

## 数据布局

- `MS/data/pose_*.jsonl.gz` 使用 MS4.2 full，含 events、extra、source_meta、pose_archive 和原始 SHA256。也支持单个完整 JSON 或 JSONL。简化 text 分片缺少必要字段。
- `POSE/pose_*.tar` 中有 `ID/pose.npz`，也可把每条放到 `POSE/ID.npz`。要求原 DWPose Wholebody 134，OpenPose 肢体顺序，首帧从零开始，时间为 0 至 5 秒，间隔 1/16 秒。
- `VIDEO/ID.mp4` 要与记录的哈希相同，原始规格为 704×1280、81 帧、16 fps。可替换参数为 `--video-tars /data/video/*.tar`，仅支持非压缩 tar 且成员文件名为 ID.mp4。多个进程会各自建立索引。不要用重编码版本冒充原视频。
- 中间文件使用原始 ID 和完整哈希关联源数据。所有手臂腿部的姿态侧别是检测器的人体侧别，正文 screen-left 和 screen-right 表示观看者画面坐标。原始值仍保存在原 MS4.2 分片和 NPZ 中，需保留这些输入。

## 先运行一个分片

使用 Python 3.10+、NumPy、Pillow 10.1+、FFmpeg。模型服务须支持 OpenAI 兼容 chat/completions、多图、JSON 输出和足够的上下文。单次通常最多 31 张图，建议至少允许 32 张图，先用真实片段检查视觉 token 上限。服务端应保留请求顺序。部署的模型名称用 PE_MODEL 指定。

```bash
python -m pip install numpy 'Pillow>=10.1'
export PE_BASE_URL=http://127.0.0.1:8000/v1
export PE_MODEL=qwen3.8-flash
# 如果本地服务有认证，配置 PE_LOCAL_KEY。不要把密钥写进代码。
export MS=/data/MS4/data
export VIDEO=/data/video
export POSE=/data/pose
python -m unittest discover -s tests -p 'test_dance_pe.py'
python -m dance_pe.batch --ms "$MS" --videos "$VIDEO" --poses "$POSE" \
  --out pilot --limit 10 --workers 2 --translate
```

上述为自部署服务示例，未在真实私有部署上压测。若推理引擎不支持 chat_template_kwargs，在 model.py 对应的本地请求分支适配。使用百炼则取消 PE_BASE_URL 和 PE_MODEL，配置 DASHSCOPE_API_KEY。百炼会收到目标帧、文字和局部图像。私有地址不会复用百炼密钥。PE_OFFLINE=1 强制只读请求缓存，缺失会报错。

## 分片生产

```bash
# 例如共 8 个任务，分别给 RANK 设置 0 到 7。各任务共用同一个输出目录。
python -m dance_pe.batch --ms "$MS" --videos "$VIDEO" --poses "$POSE" \
  --out production_v1 --shards 8 --rank "$RANK" --workers 4
```

单机可省略 rank 和 shards。哈希分片保证同一 ID 进入同一任务。使用唯一 rank，不要多个任务同时写同一分片。先检查失败数、每条延迟、显存和输出截断，再调并发。全量默认不生成中文。不要在旧输出目录混用不同模型权重版本。相同模型别名背后更换权重时使用新输出路径。

- 同一条命令再次执行会跳过已完成且签名一致的片段，部分完成的片段按请求摘要复用已有返回。原始 SHA、模型名、服务地址、翻译开关和代码参与签名。模型拒绝的可选复查会留下记录。异常样本写入失败清单，批次结束时返回非零状态。
- 主结果是 `captions-*-of-*.jsonl`，英文正文在 caption，每段的 f 是包含首尾的帧范围，正文包含并行动作。events.motion 是与该段**时间相交**的原始事件编号，不代表每个动作已被证明或写入。blind、crops、checks 同样是时间索引。checks 对应 focus.json 和 stills.json 顺序拼接。不要用重叠率当准确率。
- 每条保存 data/ID 下的 ms、watch、detail、draft、review、polished、flow、repaired、prelimit、limited、final 等阶段和 receipts.json。数值证据按 motion ID 回读原 MS4.2。pose_archive、pose_sha256、video_sha256 便于追溯。calls 目录包含提示词与原始回答，须按研究数据管理。试验时的 compose.py 为额外对照，不进入批处理。
- 可用 `python -m dance_pe.report pilot "$VIDEO" ID1 ID2 ID3` 构建小样本离线逐帧对照网页。此入口使用散装视频。加 `--old prior.jsonl` 可比较旧版。中文只用于复核。

## 流程与已知限制

1. 先连续看全身画面，再按手、腿、脚、身体朝向放大。检测器决定何时看哪里。独立观察不给坐标、原稿和预设答案。明显缺少骨架事件时仍走 RGB 分支。
2. 以连续 RGB、局部记录和英文 MotionScript 生成有时间边界的初稿。用更短的区间看原帧，可以改区间、拆动作、补回落和同时发生的动作。时间检查拒绝越界、空洞和重叠。
3. 近距离检查重复、交腕、转身和脚尖动作。把关键帧观察绑定到对应条目。英文编辑只能输出确定次序的句子。额外检查接触推断、掌心、服装、脚底着地、看不到的身体部位等。若转身时手腕轨迹合并，重新看局部而不显示有问题的原句。无 A/B 二选一裁判。
4. 只读自动检查包括时序、可解析性、措辞以及部分几何矛盾。它们不能证明每个动作正确。特别警惕多人画面、遮挡、跳跃、镜像、肢体交叉、踮脚与抬脚尖混淆。QC 标记供检查，不能直接当成 RL 白名单。
5. 当前 10 个开发样本的旧版有 188 个区间。本版从 735 条 MS 事件和 RGB 得到 236 个初稿区间，复核后 275 个。已知重点的关键词与时间窗检查从初稿 6/10 到终稿 10/10，旧版也是 10/10。这些点参与了开发。区间数和篇幅都不是独立准确率。人工抽查发现的错误也参与过本轮修订。正式生产前建议先对不同舞者、体裁、遮挡和构图做独立盲检。原始受限数据、凭据和研究视频不进入仓库。

终稿的 events[].flags 还会提示两类足部疑点。连续至多五帧中出现多次抬脚的措辞时，建议核对是否确有两次峰值和中间回落。独立全身观察与终稿在重叠时段给出相反的抬脚侧别时，建议先确认是否为交替步。这两项只供排查，不自动删样本，也不更改原句。
