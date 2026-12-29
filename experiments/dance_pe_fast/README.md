# PE-Fast v2｜舞蹈 Caption 生成与 RSI

[代码](../../dance_pe/fast) · [R5 生成提示词](skills/caption/r5.md) · [独立画面复核](skills/open_review.md) · [分项指标与验证](reports/hybrid.md) · [历史实验](reports/benchmark.md)

## 推荐的低成本试验

[先用现有 R0 与 R5 校准 20 条开发视频](fixed.md)。固定观察用于比较可核对的动作，默认追加 4 次匿名画面复核，查看手部、支撑、移动及其他未覆盖的细节。运行 `python3 -m dance_pe.fast.fixed` 生成对照，再用 `python3 -m dance_pe.fast.fixed.calibrate` 检查与盲审的一致性。下文保留[旧六维 Judge](skills/judge.md)、[历史解析器](skills/parser.md)与回放命令，供复现。

## 单条生成

```mermaid
flowchart LR
    A[81 帧视频] --> B[21 帧均匀采样与局部补帧]
    C[DWPose 与 MS4.2] --> B
    C --> D[按轨迹合并动作提示]
    B --> E[带帧号的图片和 R5 提示词]
    D --> E
    E --> F[一次 VLM 生成英文 Caption]
```

每 4 帧取一张，另取最多 8 张关节运动变化帧、4 张跟踪风险帧、4 张画面变化帧。风险事件弱化为待核查部位。模型直接看图生成一段英文，不读取旧 Caption。每次正常生成发一个请求，失败时最多重试三次。

从仓库根目录运行。需要 Python 3.10+、NumPy、Pillow、FFmpeg，以及支持多图、JSON 输出、关闭 thinking 和返回 usage 的 OpenAI 兼容服务。图片和提示词会发往指定服务，请使用获准处理这些素材的端点。

准备同一批数据的以下文件，均由使用者在本地提供。

- `videos/<id>.mp4`，704 × 1280，16 fps，共 81 帧。
- `poses/<id>.npz`，DWPose 134，像素坐标。读取 xy、valid、score、bbox。
- `ms42.jsonl`，完整 [MS4.2 记录](../../dance_pe/README.md)，含视频与骨骼文件的 SHA-256。
- `dev.txt` 和 `test.txt`，每行一个原始 id，两个集合互斥。id 仅含字母、数字、下划线及短横线。

以下示例假设数据放在已被 Git 忽略的 `.dance-fast-runs/data` 中。可按需设置 `PE_LOCAL_KEY`。

```bash
export PE_BASE_URL=http://127.0.0.1:8000/v1
export PE_MODEL=qwen38-flash-next
D=.dance-fast-runs/data
O=.dance-fast-runs/example
mkdir -p "$O"
awk 'NF {print $1}' "$D/dev.txt" "$D/test.txt" > "$O/all.txt"
python3 -m dance_pe.fast.prepare --ids "$O/all.txt" --videos "$D/videos" \
  --poses "$D/poses" --ms "$D/ms42.jsonl" --out "$O/inputs"
python3 -m dance_pe.fast.generate --ids "$D/dev.txt" --inputs "$O/inputs" \
  --out "$O/run" --workers 4
```

最终描述位于 `$O/run/captions.json` 的每条记录的 `caption` 字段。可用 `--skill` 指定自己的提示词文件。并发默认 4，按服务容量调整。

## 离线评测与 RSI

```mermaid
flowchart TD
    A[预处理一次] --> B[开发集生成]
    B --> C[固定 Judge 单独看 32 帧与候选英文]
    C --> D[与当前最佳版本配对比较]
    D --> E[按门槛接受或回退]
    E --> F{还有候选提示词吗}
    F -->|有| B
    F -->|无| G[留出集对比基线和选中版本]
```

```bash
# 单独评测现有结果
python3 -m dance_pe.fast.judge --ids "$D/dev.txt" --inputs "$O/inputs" \
  --captions "$O/run/captions.json" --out "$O/run"

# 回放 R0 至 R5，也可用 --skills 按顺序提供基线和若干候选文件
python3 -m dance_pe.fast.rsi --ids "$D/dev.txt" --test-ids "$D/test.txt" \
  --inputs "$O/inputs" --out "$O/rsi" --workers 4
```

首次实验由 Codex 阅读开发集错误证据并撰写候选。脚本回放已保存的提示词，自动生成、评分和选择版本。自己迭代时先用开发集，冻结候选后再传入可选的 `--test-ids`。结果见 `summary.json` 及各轮的 `judged.json`。请求按内容缓存，设置 `PE_OFFLINE=1` 只读缓存。服务权重更换后使用新的输出目录。

### 可选的骨骼指标试验

```bash
python3 -m dance_pe.fast.metrics --ids "$D/dev.txt" --poses "$D/poses" \
  --ms "$D/ms42.jsonl" --captions "$O/run/captions.json" --out "$O/metrics"
python3 -m unittest discover -s tests -p 'test_dance*.py'
```

每条额外调用一次纯文本解析，再将可验证的动作与二维关节轨迹做一对一匹配。用 `--factor` 调整运动幅度阈值，默认为 1。输出 `metrics-1.json` 包含分母、排除原因、配对和汇总。无有效分母时返回 null。指标仅供诊断，未参与 RSI 选择。
