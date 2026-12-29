# PE-Fast · 动作指标与独立画面复核

当前要判断的是哪条 Caption 更能让人复现视频中的编舞。先用两份已有文本校准 Judge，通过后再考虑提高采样率或更新生成提示词。**默认只运行一轮配对比较。保留 R5，除非盲审也支持替换。** 不更新权重，不自动修改提示，不用评分过滤训练集。

| 环节 | 看什么 | 产生什么 |
|---|---|---|
| 一次性视频观察 | 8 fps 基础帧和最多 7 张补帧，观察模型看不到 Caption、版本和姿态提示 | 每条最多 12 个带帧号的主要事件。DWPose 随后提供佐证，冻结到 `bank.json` |
| 文本解析 | 每条 Caption 单独解析，看不到画面、另一版或参考 | 带逐字引文的动作、阶段、方向与空间属性 |
| 程序计算 | 两份结构化记录 | 有序 F1、动作概念 F1、动作对顺序、方向、姿态与参考遗漏敏感性 |
| 限额画面复核 | 每个入选片段一次看原画面、可用手部放大图与匿名 A/B，不看参考库、分数或选择原因 | 手部、支撑变化、整体移动及其他主要动作的独立证据。可以两版都漏，也可以看不清 |
| 人工盲审 | 视频采样帧、同帧手部放大和完整 A/B | 验证自动排序是否可信。仅在展开自动分析前作出的选择进入校准 |

## 第一步 · 复用开发集 R0 与 R5

从仓库根目录运行。准备 Python 3.10+、NumPy、Pillow 9.1+、支持 `-fps_mode passthrough` 的 FFmpeg 和[原数据布局](README.md)。模型端点需支持最多 48 张图片、JSON 输出、seed、关闭 Thinking、usage 和对应上下文长度。只向获准处理原视频和 Caption 的端点发请求。下面的地址和名称为部署示例，沿用已有节点的配置。可选 `PE_LOCAL_KEY`，建议将 `PE_REVISION` 设为实际权重版本。

```bash
export PE_BASE_URL=http://127.0.0.1:8000/v1
export PE_MODEL=qwen38-flash-next
D=.dance-fast-runs/data
R=.dance-fast-runs/example/rsi
O=.dance-fast-runs/hybrid-20
python3 -m dance_pe.fast.fixed --data "$D" --out "$O" --name calibration \
  --baseline "$R/r0/captions.json" --candidate "$R/r5/captions.json" --plan
python3 -m dance_pe.fast.fixed --data "$D" --out "$O" --name calibration \
  --baseline "$R/r0/captions.json" --candidate "$R/r5/captions.json" --workers 2
```

- 初次使用新目录。旧 8 事件版本的缓存和评分不可混用。`--plan` 只检查清单和 Caption 并显示预算。`--prepare-only` 只做 CPU 视频预处理。中断后用原命令恢复，已有完整缓存可设 `PE_OFFLINE=1` 验证。
- 仅从 `dev.txt` 确定性选择 20 个原始 ID。`--ids` 可限制到开发子集，`--limit` 调整数量。检查开发与测试 ID 和视频摘要。来自同一源视频的不同切片应按来源分组划分。**勿按 PE001 等展示编号跨批次拼接**。可接受带 `caption` 字段的历史 `judged.json`。已有摘要不符会中止。缺少来源哈希的老记录会提示并列在 `id_only`，使用前核对原始清单。
- 冻结样本、评测源码、图像、模型配置、评测提示词、视频参考和手部图摘要。比较不同生成版本时沿用同一 `O` 和不同 `--name`。更换评测器、模型权重或媒体后使用新目录重评双方。不要同时启动两个进程写相同目录。

### 请求预算

默认额外复核数量为 `min(4, N//5)`，用 `--open-budget` 调整。`--open-budget 0` 关闭额外视觉推理，手部局部图和人工盲审仍可用。下面按 20 条、首次成功、不同输入且未跨样本命中相同文本缓存估算。

| 运行方式 | 建立参考 | 新生成 | 画面复核 | 纯文本解析 |
|---|---:|---:|---:|---:|
| 已有 R0/R5，首次校准 | 20 | 0 | 4 | 40 |
| 直接从历史 R5 测密采样，首次冷启动 | 20 | 20 | 4 | 40 |
| 沿用已校准目录，每个新候选 | 0 | 20 | 4 | 20 |
| 量产 20 条 | 0 | 20 | 0 | 0 |

观察、解析与复核用温度 0、seed 100，首次最多 768 tokens。输出无效时只重试一次，温度 0.1、seed 101、上限 1024。生成使用原 R5 解码参数，最多重试三次。实际 GPU 时间取决于帧数、图像分辨率、上下文和并发。

## 第二步 · 校准自动排序

在浏览器打开 `$O/runs/calibration/review.html`，先为整组选择 A、B、相当或无法判断，再展开分析。可以记录争议时刻。导出 `votes.json`，将路径传入下列命令。盲审页内嵌私有画面，关闭页面前保存投票。原始报告、投票和缓存均留在本地。

```bash
python3 -m dance_pe.fast.fixed.calibrate \
  --run "$O/runs/calibration" --votes "$HOME/Downloads/votes.json"
python3 -m dance_pe.fast.fixed.stress --bank "$O/bank.json" > "$O/stress.json"
```

`calibration.json` 会检查样本、A/B 映射和本次结果摘要。重复或错配拒绝处理。未答、已揭盲后重选、人工平局和无法判断单列。主判据 `metrics.screen` 的分母是**全部能分出偏好的盲审对**。程序打平、缺失、弃权均不算判对。同时列出实际判优覆盖率、判优时的一致率、反向案例 ID 和 95% Wilson 区间。另报原始有序 F1、动作概念 F1、顺序召回和方向召回的对照，避免看完结果才挑指标。

- `diagnostic_only` 表示评分只能定位问题。优先查看程序判反的样本和两版都遗漏的动作。不要据此自动选版。
- `screen_only` 表示这批样本支持辅助筛选。要求全组完成且无非盲选择，明确偏好至少 10 条且不低于总数一半，主判据一致率区间下界大于 0.5，判对数超过恒选样本中多数胜方。全选 R5 即便碰巧一致，也不足以验证区分能力。这是探索性门槛，不代表跨数据集有效。Wilson 区间假设片段独立，未计同舞者、同歌曲、抽取随机性或标注分歧。
- 开放复核依赖模型，且是有偏抽样，不能当成人工 GT 或全库错误率。先用盲审校准，最终用未参与选版的视频验证，再看下游 H3 的动作遵循和卡点。

[指标来源、受控干预结果与已知盲区](reports/hybrid.md) 给出了各项分母和复现实验。

## 第三步 · 只改一个变量

使用已校准的 `O` 复用参考与文本缓存。默认候选保持 R5 提示词，只提高采帧密度。要归因于采帧，原 R5 与新候选必须使用相同模型和解码配置。

```bash
python3 -m dance_pe.fast.fixed --data "$D" --out "$O" --name dense-r5 \
  --baseline "$R/r5/captions.json" --workers 2
```

若密采样获盲审支持，后续以 `$O/runs/dense-r5/captions.json` 为基线，在相同输入上只修改生成 Skill。用 `--name r6 --skill /path/to/r6.md` 指定自己编写的候选。若校准失败，先查看 `judged.json` 中的未对齐动作、`open.json` 的证据与原视频。确认问题来自观察或抽取后再整体更换 Judge 重评。

### 如何看结果

`summary.json` 保留原始 `wins/ties/losses` 和配对 F1 差值的 2,000 次 Bootstrap 95% 区间。`screen_counts` 加入参考敏感性弃权。`metric_screen` 在有效配对至少 10 条且覆盖率至少 90%、无无效抽取、有姿态证据、区间下界大于零、弃权后胜多于负、准确率和召回等护栏通过时给出 `review_candidate`。否则保留基线。若开放复核另外发现候选风险、可能改进、共同漏写或无效复核，顶层 `recommendation` 改为 `review_open_evidence`。无论分数升降都保留这些案例。所有建议仅供复核。

## 量产与测试

量产只运行预处理和生成，正常每条视频一次视觉生成。示例中的 `dev.txt` 替换为实际生产清单。

```bash
P=.dance-fast-runs/production
python3 -m dance_pe.fast.prepare --fixed --ids "$D/dev.txt" --videos "$D/videos" \
  --poses "$D/poses" --ms "$D/ms42.jsonl" --out "$P/inputs"
python3 -m dance_pe.fast.generate --ids "$D/dev.txt" --inputs "$P/inputs" \
  --out "$P/run" --workers 2
python3 -m unittest discover -s tests -p 'test_dance*.py'
```
