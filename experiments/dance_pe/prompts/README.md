# 早期 Caption 编辑提示词

本目录保留不同阶段的模板，便于回查当时如何处理引用、无锚点动作和润色。它们属于不同对照，不能直接按文件名顺序拼成一个生产提示。

| 目标 | 模板 |
| --- | --- |
| 只修改原有英文表述 | [SOL61 output refine v1](sol61.output-refine.v1.txt) · [refine v2](sol61.refine.v2.txt) |
| 给定原文，补充画面细节 | [visual add v1](sol61.visual-add.v1.txt) · [独立输出观察记录](sol61.step1.visual-observe.v1.txt) |
| 测试移除原文依赖 | [只看视频](01-video-only.txt) · [可选锚点对照](02-optional-anchor-control.txt) |
| 从已有姿态确定检查窗口 | [路线 C](../route_c/verify-window.txt) |
| 早期助手试写后整理的两步方案 | [MS4 模板](ms4-two-pass.md)，没有独立的 Qwen 验证 |

PE 3.3 的实际提示与结构校验在 [观察和修改](../../../dance_pe/verify_phases.py)、[换序判断](../../../dance_pe/rsi_trial.py)、[策略提案](../../../dance_pe/rsi_fit.py) 和 [问答更新](../../../dance_pe/rsi_skill.py)。最终采用的技能及未通过的提案见 [summary.json](../pe33/summary.json) 的 skill.lock。
