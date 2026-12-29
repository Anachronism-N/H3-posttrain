# PE-Fast · 固定动作证据的低成本对照

首轮只验证一个改动。复用原 R5 的开发集 Caption，保持 R5 生成提示词，候选使用 8 fps 基础帧和最多 7 张补帧。两版都用同一份独立视频观察、同一解析器和同一匹配程序评估。**先看 20 条配对是否值得继续，不重跑六轮 RSI。** 旧实验仍可按 [历史流程](README.md) 回放。新指标不能与旧版五分制直接比较。

## 在计算节点运行

使用原分支的 Python 3.10+、NumPy、Pillow、FFmpeg 和 OpenAI 兼容多图端点，无需训练或新增模型。服务应支持每个请求至少 48 张图、JSON 对象、seed、关闭 Thinking、usage 和足够的上下文。只使用获准处理数据的服务，图像和英文会发到该地址。沿用已有 PE_BASE_URL、PE_MODEL 和可选的 PE_LOCAL_KEY。PE_REVISION 建议填写实际部署的权重版本，同名模型切换权重时必须更换版本和输出目录。

从仓库根目录运行。D 包含 videos/、poses/、ms42.jsonl、dev.txt 和 test.txt，格式沿用 [原实验](README.md)。BASE 指向**开发集** r5/captions.json，也可用对应 judged.json，按原始 ID 找 caption 字段。若旧文件没有来源哈希，请先确认来自同一批原始 ID。下面使用旧 README 示例中的目录。

```bash
export PE_BASE_URL=http://127.0.0.1:8000/v1
export PE_MODEL=qwen38-flash-next
D=.dance-fast-runs/data
BASE=.dance-fast-runs/example/rsi/r5/captions.json
O=.dance-fast-runs/fixed-20
python3 -m dance_pe.fast.fixed --data "$D" --baseline "$BASE" --out "$O" --plan
python3 -m dance_pe.fast.fixed --data "$D" --baseline "$BASE" --out "$O" --workers 2
```

- 默认在 dev.txt 内根据 ID 哈希确定性选择 20 条。--ids 可限制在指定的开发集子集，--limit 调整数量。检查 dev/test 的 ID 和视频 SHA-256，测试集不会用于本轮推理。相同源视频的不同切片仍需在切分时按来源分组。
- --plan 只检查清单、Caption 和预算。--prepare-only 执行 CPU 预处理并锁定样本和图像。首次在线运行前不要设置 PE_OFFLINE=1。中断后用原命令恢复。已有成功缓存时可用 PE_OFFLINE=1 重放，缺失缓存直接报错。
- 如两版文本都有，可加 --candidate /path/to/other/captions.json --name existing，跳过候选生成。后续只修改生成 Skill 时加 --skill /path/to/skill.md --name r6，沿用同一 O 和样本。切换基线或候选时用新名字。独立重复实验必须用新 O。
- 首轮每条最多需要一次视频观察、一次候选生成、两次独立的短文本解析，20 条共 40 次带图和 40 次纯文本初始请求。命中缓存会减少请求。两种抽取默认温度 0，seed 100，上限 768 tokens。失败时仅重试一次，温度 0.1、seed 101、上限 1024。生成沿用原 R5 参数，最多重试三次。固定基线后每个新候选通常只需一次生成和一次纯文本解析。这里的请求数不是 GPU 时长估算。
- 生产只执行下文的 prepare 和 generate，不调用任何 Judge。开发集固定评测有额外的成本。

## 如何决定下一步

打开 `$O/runs/dense-r5/review.html`，先盲看 A/B，核查转身、移动、脚步、次序和收尾。点击选择后再展开证据，最后导出 votes.json。页面内置压缩的采样帧，可拷到本机离线打开，含私有内容，请勿提交仓库。展开证据后才选择会标为 blind=false。争议处以原视频为准。

再读同目录下的 summary.json 和 judged.json。**先确认能否识别真正的差异，再决定要不要扩大样本。** 若程序偏好与盲审相反，检查具体未匹配事件，保留原 R5。新设置不能直接向整库放量。

|字段|含义|
|---|---|
|mean_f1、delta_mean_f1、ci95|逐片段有序 F1 的均值、候选减基线、按片段配对重采样 2,000 次的百分位区间。未计模型波动或同源相关性|
|precision、recall|所有有效配对的匹配总数分别除以文本、视觉的可比较事件总数。仅表示抽取后的事件一致程度|
|missing_actions、extra_actions|只按动作类别做一对一匹配后，视频或文本中剩余的事件。未匹配不等于真实遗漏或幻觉|
|spatial_loss、order_loss|加入可比空间属性后损失的匹配数，再加入时间约束后进一步损失的匹配数|
|pose_hits、pose_refs、pose_recall|在 16 fps 骨骼可以佐证的视觉事件子集上的有序匹配数、分母和召回率|
|landmark_hits、landmark_refs、landmark_recall|独立于 RGB 观察的大幅骨骼动作类别在文本中出现的数量、分母和比例。按视频和类别去重，不评价顺序或次数|
|parsed_fraction、detail_hits|可比较标签占已提取文本事件的比例，及匹配事件明确写对的画面侧和目标属性数量。未知属性不获细节分|
|invalid、no_reference|解析无效或缺乏可比视觉参考的样本。双方一起退出配对统计。空文本事件面对有效参考记零召回|

每个视频和文本各抽取至多 8 个主要事件。程序通过动态规划求最多可匹配事件数 M，优先保留有明确相同属性的配对。一个事件只能被使用一次，时间区间互不重叠时不能逆序，明确同时的两件事需要有重叠的观察区间。F1 = 2M / (视频可比事件数 + 文本可比事件数)。other 不参与匹配，? 不推断。画面初始位置、移动方向及生理侧分开处理。空间损失和时序损失用于解释分差，不重复扣分。所有索引从 0 开始，复核页从 1 编号。

本轮选版规则是保守的试验起点。少于 10 个配对、可比片段低于 90%、有无效抽取、两类姿态证据都缺失、F1 差值区间下界不大于 0，任一都会给出 keep_baseline。还要求汇总 precision、recall、两类姿态命中、明确属性命中和可比标签占比均无退化，时序与空间损失不增加。通过后仅提示 review_candidate，需盲审确认。不会自动替换生产 Skill，也不会自动删掉训练数据。

## 评测边界和复现

1. 模型通过[共同动作词表](skills/fixed_events.md)分别[观察视频](skills/fixed_video.md)和[抽取原文](skills/fixed_text.md)。前者看不到候选、姿态提示和版本，后者看不到画面、参考动作或另一条 Caption。模型不打主观维度分。检查帧号、标签、逐字引文和阶段顺序。一次观察仍可能看错，模型没有提取的动作不能靠 F1 自行恢复。
2. [姿态验证](../../dance_pe/fast/fixed/pose.py)只提供正向佐证。稳定轨迹、变化方向、时间重叠及可验证的腕部终点用于核对视频观察。独立动作清单将原骨骼提取幅度阈值乘 1.5，每个类别只保留一个最强区间。二维投影不能确认接触、深度和人体解剖左右。DWPose 与生成提示共享来源，不能充当独立真值。
3. 输出根目录锁定样本、输入帧、评测源码、模型配置、提示词以及 bank.json 的摘要。新候选复用该参考，变更评估标准须在独立目录重新对双方评分。缓存键覆盖推理参数、重试配置、输入和 PE_REVISION。旧缓存缺这些字段，只在显式离线、未设版本的历史回放中回退读取。不要并发运行多个进程写同一 O。
4. 开发样本只是低成本筛查。用同一模型生成与观察仍可能有共同偏差。8 个事件的上限也会影响复杂舞段。旧 R5 可能使用不同推理服务，若版本不同，结果不能单独归因于帧密度。切勿以这批开发结果替代独立论文测试集。

## 生产入口和本地测试

```bash
P=.dance-fast-runs/production
python3 -m dance_pe.fast.prepare --fixed --ids "$D/dev.txt" --videos "$D/videos" \
  --poses "$D/poses" --ms "$D/ms42.jsonl" --out "$P/inputs"
python3 -m dance_pe.fast.generate --ids "$D/dev.txt" --inputs "$P/inputs" \
  --out "$P/run" --workers 2
python3 -m unittest discover -s tests -p 'test_dance*.py'
```

以上以 dev.txt 演示，量产时替换成实际清单。常规每条单次生成，输出仍为 captions.json。固定采样取 F0 到 F80 的 41 张偶数帧，按原 pose/risk 优先级最多补 7 张奇数帧。不得仅手改 input.json 而遗漏图像。

本地验证使用旧 PE200 数据，未使用本次飞书留出集。200 条代码实跑的平均采样张数为 47.17，范围 44–48，最大观察间隔 125 ms。按原 skeleton.extract 默认阈值，在首尾跨度 3–5 个源帧间隔的 784 个短区间中，闭区间内至少三张观察帧的数量为旧 Judge 166、旧生成器 518、新采样 699。独立姿态清单在 168/200 条上有至少一个动作。仅验证输入密度和可用证据，未测得 Qwen 语义准确率或下游视频生成收益。
