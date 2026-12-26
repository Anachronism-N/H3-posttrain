# 第二阶段 · 使用 PE 3 检查动作控制

生成前先检查打分能力。已有 PE 3 的英语和 RGB，选同一舞者出现的相反动作。每条需有两个合格区间。根据姿态的腕部高度差或双腕的垂直变化选择清楚的例子，左右与上下各取最多 12 条且不重复视频。弱标签来自姿态，与 PE 生成过程共享信号，不能作为独立人工真值。

以下 score 和 direct 会将静音画面传给百炼 Qwen3.8 Flash，使用环境变量 DASHSCOPE_API_KEY。其他步骤不调用云服务。使用未调速的 81 帧 16 fps 输入、原始 134 点 NPZ 和 PE3 英文 JSONL，含 case、id、video_sha256、pose_sha256、events。每个新版本用新目录。页面默认从同级 PE200/media 读取原视频。

```bash
python -m video_rsi.contrast "$RUN" --phase select --captions "$CAP" --poses "$POSE"
python -m video_rsi.contrast "$RUN" --phase score --videos "$VIDEO" --workers 4
python -m video_rsi.direct "$RUN" --videos "$VIDEO"
python -m video_rsi.contrast_review "$RUN"
python -m video_rsi.time_control "$RUN" "$CAP" "$POSE"
```

先看两次换序或两种问法能否稳定答对，再看同片两个相反区间能否均通过。整段为有目标帧号的九张拼图，局部为拆出的单帧，两者有布局及 JPEG 编码差别。直接问答是探索性追加的策略。time_control 排除已选片段，仅用文本规则选出另一些指令，比较对应姿态与前后错开 16 帧的姿态，要求两者都可测。每片先平均再按视频重采样 5000 次。左右用最后一帧的腕高差，上下用双腕共同位移。该对照与音乐拍点无关。

## H3 部署

沿用 video_rsi/README.md 的 H3 环境、DiffSynth 补丁与模型。生成不需要百炼。可用提供的私有输入包，或自行构建动作输入。给定六条 PE 3 的 case 编号固定，若切换数据需先重新指定实验编号。clock 目录需另备真实配对的 pairs、index、rhythm 与 images。两种探针样本互不配对。

```bash
python -m video_rsi.action_pilot build "$KIT/bundle" --captions "$CAP" --videos "$VIDEO"
python -m video_rsi.action_pilot plan plan-only --bundle "$KIT/bundle"
```

已有输入包时跳过以上命令。进入仓库根目录，准备路径后分阶段运行。各阶段使用新输出目录，pilot 仅验证链路，和 actions 有两条重叠，不能重复计数。

```bash
export KIT=/data/PE3-pilot OUT=/data/control-v1 WEIGHTS=/models/H3/Ref2VA
export SCAIL=/models/scail_pose
bash video_rsi/pe3_pilot.sh pilot
bash video_rsi/pe3_pilot.sh actions
bash video_rsi/pe3_pilot.sh clock
bash video_rsi/pe3_pilot.sh score
```

每个动作样本使用原始第一帧作参考。在 6 个样本上分别使用短上下文、PE3 稠密上下文。中间加入相同的正面、双手到胸前、短暂停留和返回，只交换一条目标命令。稠密版保留完全落在 24–56 帧之外的开头和结尾，另跑未经编辑的 PE3 全文。上下文同时改变了动作负荷和长度，不能直接解释为长度效应。种子 42、43 固定。共 60 条，另用旧 SOL61 小组做 3 条原图文 × 3 种时钟 × 2 种子，共 18 条。若需分配不同 GPU，可对每个 case 和 context 分进程执行 action_pilot generate，切勿覆盖输出。

action_scores.json 报告中间 1.5–3.5 秒的姿态响应。侧别以两腕高差为准，举落以双腕相对胸前的共同高低为准，比较 15% 和 85% 分位的偏移。A 应为正、B 应为负，超过 0.25 个躯干长度算探索性通过。缺失按失败计入，原片不进入 A/B 成功率。该指标只能衡量目标姿态，无法证明完整路径或顺序。应逐片核对目标时刻、其他动作保留、人物身份、自然度和画质。按参考图先聚合种子。与 clock 的独立相位响应均确认后，再决定是否开展偏好训练。没有通过这两种检查前，不要将 VLM 的偏好作为唯一奖励。
