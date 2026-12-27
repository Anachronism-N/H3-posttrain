# 舞蹈编舞 Caption · 版本与实验索引

[PE 3.3 复现入口](../../dance_pe/PE33.md) · [RSI 结果](../../dance_pe/RSI.md) · [代码](../../dance_pe/) · [生成英文编舞](../../dance_pe/README.md)

本目录对应音乐到文本编舞再到视频生成项目中的训练数据准备。实验用真实视频及姿态检查英文编舞。PE 3.3 只评估改稿策略和视觉问答提示，没有更新视频生成器或 Captioner 的权重。表中版本链接指向 GitHub 上的历史提交，方便复现当时的行为。

## 从哪里开始

| 需求 | 入口 |
| --- | --- |
| 从单条或批量姿态 NPZ 恢复动作与英文事件 | [MS4.2 提取](ms42/README.md) · [结构和时序](ms42/format.md) |
| 从 16 fps 原片生成英文 Caption | [服务与数据布局](../../dance_pe/README.md) · [PE 3.2 开关](../../dance_pe/PE32.md) |
| 复现 PE 3.3 选择策略、校准和问答 | [生成候选与对照](../../dance_pe/PE33.md) · [冻结策略](pe33/frozen.json) · [测试前记录](pe33/pretest.md) · [汇总](pe33/summary.json) |
| 查看英文稿下游如何用于 H3 | [图文与节拍接口](../sol61_i2v/README.md) · [动作干预](https://github.com/Anachronism-N/H3-posttrain/blob/455be21409361c6ac895af7e207262b9476d3963/video_rsi/PE3.md) |

## 历史步骤

| 阶段 | 保存的代码、记录与边界 |
| --- | --- |
| SOL61 | [图文配对](https://github.com/Anachronism-N/H3-posttrain/tree/b9ea7126638d4669d355c3ea7b20837c6500b676/experiments/sol61_i2v) · [句子定位与视觉编辑](../sol61_visual/README.md) · [早期 Prompt](prompts/README.md) |
| Qwen 397B 的 PE v2 | [200 条复核表汇总](reports/pe397-v2.json)。358 行包括 40 行无新增占位。335 行没有视频判断，不能从文本定位成功率推断视觉精度。 |
| 姿态候选路线 C | [说明、复算与测试](route_c/README.md) · [原始信号核验](route_c/source_check.json) · [候选规模](route_c/summary.json) · [局部核验问题](route_c/verify-window.txt) |
| MotionScript | [MS4.2 统计](ms42/summary.json) · [原包对照](ms42/reference.json) · [20 条对齐规则](reports/align20.md) · [六条备选流程与基线](reports/ms5.md) · [采样量](reports/ms5.json) |
| Qwen3.8 Flash 试跑 | [初版代码](https://github.com/Anachronism-N/H3-posttrain/tree/a349c0135e2d1a52b2673dc1c9d1b6aab21289b3/dance_pe) · [10 条复核](reports/pe38.md) · [统计](reports/pe38.json)。文件中的 PE38 表示模型版本。 |
| 200 条批处理 | [历史基线及缺失复查和翻译恢复补丁](https://github.com/Anachronism-N/H3-posttrain/tree/ba231569c70ea88895a8499a2f03bf51d484965e/dance_pe) · [测试报告](reports/pe200.md) · [统计](reports/pe200.json) |
| PE 3.0 | [方向与动作保真](https://github.com/Anachronism-N/H3-posttrain/tree/62c6d16fece1e118b5fdc5d25246182e839db2c5/dance_pe) · [200 条复核](reports/pe3.md) |
| PE 3.0 下游对照 | [动作判别与 H3 实验计划](reports/pe3-control.md) · [判别结果](reports/pe3-control.json) · [时移对照](reports/pe3-time.json) · [视频 RSI](https://github.com/Anachronism-N/H3-posttrain/tree/cc73acad725aec1bbad0699b7b4da16bbfa39e2f/video_rsi) |
| PE 3.1 | [局部复查代码](https://github.com/Anachronism-N/H3-posttrain/tree/6b8b30326bef00fc40503df540e56211407c018a/dance_pe) · [汇总](reports/pe31.json) |
| PE 3.2 | [原版](https://github.com/Anachronism-N/H3-posttrain/tree/4cb832b9bb6064b2aa6932db58c09ffcfba2584f/dance_pe) · [说明](../../dance_pe/PE32.md) · [汇总](reports/pe32.json) |
| PE 3.3 | [原始实验提交](https://github.com/Anachronism-N/H3-posttrain/commit/2df8b74b9867ce2772aac3236cca7c76acfcf2ca) · [复现说明](../../dance_pe/PE33.md) · [结果解读](../../dance_pe/RSI.md) |

另有两个独立入口。[PE 3.2A](https://github.com/Anachronism-N/H3-posttrain/blob/dd9797027f2a663229be3b09d33d434f7e07cca9/dance_pe/PE32A.md) 是另一条视觉复核实验分支。[PE 3.4](https://github.com/Anachronism-N/H3-posttrain/blob/0c7edd28dcfe60b57d79b228a64e5f58a0f9f7d2/dance_pe/PE34.md) 在终稿导出前核验属性。两者的开关均在各自版本中。

## 复核范围

本分支提供程序、模板、汇总和历史实验说明。原片、原姿态、每条 Caption、盲评票、模型请求与响应以及含逐条数据的网页留在原工作区。各报告中的费用、命令、网址及帧率对照均指当次实验。当前英文生产入口直接读取 16 fps 画面。抽查、规则命中与对照题得分都不能换算成全量动作真值准确率。
