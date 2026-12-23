# M2D 第二阶段｜SOL61 图文输入与可选节拍条件

目标是直接优化视频生成器对动作描述的执行能力。默认每条训练输入只有一张参考图和一段原始英文编舞描述。第一阶段保持冻结，本入口不解析 TIM，也不需要人工增加动作峰值标签。先做图文基线，节奏走独立的数值通道。

## 用哪些数据

固定 [avagelion/dance-data](https://huggingface.co/datasets/avagelion/dance-data/tree/a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d) 的版本 `a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d`。下表的路径都相对于这个数据集。

| 优先级 | 路径 | 用法 |
|---|---|---|
| 必需 | [sol61_captions](https://huggingface.co/datasets/avagelion/dance-data/tree/a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d/sol61_captions) 下的 train、val、test 三份 JSONL | 用 `sol61_choreo_text_v2` 的 `motion_caption`，保留首行舞种、换行、全文和原始顺序。先按 split 隔离，再筛选 gate |
| 有现成图片即可跳过 | [videos_tars](https://huggingface.co/datasets/avagelion/dance-data/tree/a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d/videos_tars) | 通过同 ID 的 MP4 取首帧，训练无须 GT 视频作为回归目标 |
| 节奏实验 | [dwpose_pose_beats_tars](https://huggingface.co/datasets/avagelion/dance-data/tree/a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d/dwpose_pose_beats_tars) | 用 `<id>/beats.json` 的秒级拍点和小节强拍。配套姿态只用于离线诊断，RL 奖励需重新检测生成视频 |
| 评估与复核 | [audio_tars](https://huggingface.co/datasets/avagelion/dance-data/tree/a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d/audio_tars) | 同 ID 的原始 WAV，用于盲听、重算拍点、构造错拍和换歌对照，第一轮生成器无须加载 |
| 对齐来源 | [ms_original_planner_dataset_v1](https://huggingface.co/datasets/avagelion/dance-data/tree/a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d/ms_original_planner_dataset_v1) 和 raw_motionscript_packs | 查文件哈希或句子对应的事件范围。不要把其中的 target_text 覆盖到默认 caption 上 |

首轮无需同时混入 NZC415/m2d 的其他 caption、手部 ROI 或 3D 姿态标注。一个视频分片和一个姿态分片的编号没有可靠的对应关系。以 ID 对齐，不能按行号、tar 编号或历史绝对路径拼接。目录中旧的 `video_path` 在其他集群可能完全无效。

### 本次核对

三份 caption 文件 SHA256 和仓库的 [来源记录](../../captionlab/configs/sol61_source_audit_20261111.json) 一致。以下数量由三份完整 JSONL 复算，未按真实图片或节拍覆盖率过滤。

| 划分 | 全部 | gate 通过 | 通过后按视频来源去重 |
|---|---:|---:|---:|
| train | 198,315 | 197,578 | 196,942 |
| val | 11,098 | 11,044 | 11,043 |
| test | 11,254 | 11,203 | 11,202 |

跨划分重复 ID 与 `source_group_id` 均为 0。来源组是视频哈希，同歌、人物或近重复内容仍需额外核对。gate 仅代表自动筛选。数据集卡中的许可和审核状态仍未确定，公开发布只含代码与汇总，本分支没有上传媒体、真实 caption 或私人路径。

[原始格式说明](https://huggingface.co/datasets/avagelion/dance-data/blob/a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d/sol61_captions/README.md) 中的左右是**画面左右**。动作描述主要涉及手腕相对肩膀的移动和肘膝投影角度变化。原文没有精确时间戳。`gestures` 记录文本与来源事件的对应关系，不能直接解释为单个动作的精确峰值时刻。

## 在节点上准备小样本

从 H3-posttrain 仓库根目录执行，建议 Python 3.10 以上。下面使用 [HF CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) 下载一份标注和一个视频分片。如已有按 ID 命名的图片，可完全跳过下载视频。原始 MP4 路线依赖可执行的 ffmpeg，图片路线依赖 Pillow。请将工作目录放在有充足空间的私有存储中。

```bash
git switch codex/sol61-image-caption-rl
python -m pip install -r captionlab/requirements-cpu.txt huggingface_hub
export DATA="$PWD/.sol61-i2v/data"
export RUN="$PWD/.sol61-i2v/train8"
export REV=a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d
hf download avagelion/dance-data sol61_captions/train_captions.jsonl \
  --repo-type dataset --revision "$REV" --local-dir "$DATA"

hf download avagelion/dance-data videos_tars/part_0000.tar \
  --repo-type dataset --revision "$REV" --local-dir "$DATA"
python -m captionlab.sol61_i2v \
  --split train --captions "$DATA/sol61_captions/train_captions.jsonl" \
  --videos "$DATA/videos_tars/part_0000.tar" --limit 8 --seed 42 --out "$RUN"
```

如果已有图片，令 `REFS` 指向含 `<id>.png`、`<id>.jpg`、`<id>.jpeg` 或 `<id>.webp` 的目录或解压前的普通 tar。

```bash
python -m captionlab.sol61_i2v \
  --split train --captions "$DATA/sol61_captions/train_captions.jsonl" \
  --images "$REFS" --limit 8 --seed 42 --out "$PWD/.sol61-i2v/refs8"
```

同一 ID 出现两份媒体时程序报错。视频会逐个检查内容哈希，已有图片只按文件名匹配，身份需独立确认。程序优先在实际可用的媒体中筛选，再按 seed 和 ID 排序，每个视频来源最多取一条。需要正式划分时固定媒体范围和清单，跨多分片均匀抽样并报告舞种分布，不能把第一分片当成正式训练集。`--local-subset` 只用于显式本地子集，跳过整文件 SHA 校验，仍校验每行字段。输出目录必须为新路径，避免覆盖旧实验。

### 产物与读取方式

| 文件 | 内容 |
|---|---|
| pairs.jsonl | 严格两列 `image` 和 `caption`。图片路径相对于该文件 |
| images/ | 已选参考图，PNG |
| index.jsonl | 样本 ID、行号、分组、split、原文哈希、图片哈希、gestures 和拍点可用性 |
| rhythm.jsonl | 仅写入已找到的音频时钟，按 ID 关联，缺失不补虚假 BPM |
| h3_smoke.json | 前至多 3 条转成现有 H3 的 `image_path` 和 `motion_caption` 等字段。图片为绝对路径，迁移时应重新生成 |
| report.json | 文件校验、去重、筛选和节拍覆盖数 |

纯图文入口也支持自行准备的两列 JSONL，完全不需要 SOL61 元数据。示例中的句子为人工编写。

```json
{"image":"images/example.png","caption":"Dance style: contemporary\nBoth hands sweep outward as the knees soften."}
```

```python
import os
from pathlib import Path
from captionlab.sol61_pairs import ImageCaptionPairs

ds = ImageCaptionPairs(Path(os.environ["RUN"]) / "pairs.jsonl")
pair = ds[0]
image_path, motion_caption = pair["image"], pair["caption"]
```

在已有 H3 节点环境做首次推理。H3 的纯视频入口会自行包装自然语言，不能再把整条 JSON 塞入 prompt。

```bash
python scripts_omnidance/exp/ms/h3_video_infer.py \
  --caption-json "$RUN/h3_smoke.json" --weights-root "$H3_WEIGHTS" \
  --out "$RUN/h3_seed42" --limit 1 --seed 42
```

## 节拍通道独立开关

将 `BEATS` 指向已下载的姿态节拍 tar 目录或按 `<id>/beats.json` 布局的目录。加上 `--beats "$BEATS"` 记录可用时钟，`--require-beats` 额外排除缺拍记录。若需要图文与节拍对照，在同一份有拍点的清单上分别关闭和启用节奏读取，避免样本变化。

```bash
export BEAT_RUN="$PWD/.sol61-i2v/with-beats"
python -m captionlab.sol61_i2v --split train \
  --captions "$DATA/sol61_captions/train_captions.jsonl" \
  --videos "$DATA/videos_tars" --beats "$BEATS" --require-beats \
  --limit 8 --seed 42 --out "$BEAT_RUN"
```

```python
import os
import numpy as np
from pathlib import Path
from captionlab.sol61_pairs import ImageCaptionPairs
from captionlab.sol61_rhythm import features

path = Path(os.environ["BEAT_RUN"]) / "pairs.jsonl"
plain, synced = ImageCaptionPairs(path), ImageCaptionPairs(path, rhythm=True)
assert plain[0]["caption"] == synced[0]["caption"]
grid, valid = features(synced[0]["rhythm"], np.arange(124) / 24)
```

BPM 由 60 除以拍间距中位数估算。五维特征依次为拍点脉冲、强拍脉冲、拍内相位的正弦与余弦、归一化速度 BPM/120。模型还可读取有效位掩码。只有速度不能确定第一拍的位置。空拍点返回全无效，单拍没有速度估计，音频末尾外的填充全部无效。文件来自音频时钟，不能证明人体已经踩拍。

[VideoRhythmAdapter](../../captionlab/sol61_adapter.py) 是独立的、初始残差为零的 PyTorch 模块。它可在视频 patch 投影后接收二维 token 表，以及按真实 VAE 时间位置重新采样的节奏特征和有效位。slot_ids 按 token 行指定其时间位置，参考图、文本及其他非目标行用 -1。H3 的 124 帧输出对应 37 个 latent 时间位置，必须核对真实的 VAE 时间映射、打包顺序和参考行。上面的 124 行示例用于视频帧诊断。不能把去噪步或视频帧号直接当作 latent 位置。模块尚未挂到 H3 前向或 ART 回放中，单独加载时钟不会改变成片。

## 建议训练顺序

1. 先挑 8 至 32 组图文，每个条件共用 4 个固定种子。生成时只使用图片和原文。对腕部方向、肘膝屈伸、次数和先后关系做局部核验。训练奖励应对可见性和镜头运动有处理，不能把按解剖左右写的旧 TIM 规则原样复用。不可确定的动作单列覆盖率。别对原文没有约束的脚步、朝向或躯干姿势强行扣分。
2. 人工检查同组是否可排序，动作和质量奖励校准后直接在视频 DiT 上做 LoRA RL。组内固定参考图、完整段落和可选节拍条件，仅改变采样噪声。先测单步与小批量更新。图文组不以隐藏的歌曲精确拍点作为主要优化目标。
3. 保持图文和随机种子固定，再比较 BPM、完整拍点和相位、局部错拍。时间控制要排除相同 BPM 不同相位、整体时移与抖动模板。以原音轨盲评、动作正确率、时间响应、身份与视觉质量共同判断。若需要动作级落点，另行标定少量时间对齐样本，不改默认 caption。

## 已做的验证

```bash
# 使用已安装 torch 的节点环境
python -m pytest -q tests/test_captionlab_sol61_i2v.py
python -m pytest -q -c captionlab/pytest.ini
```

本地 16 项新增 CPU 测试和 CaptionLab 合计 780 项通过。从一个真实视频分片的前 9 个完整成员中得到 7 条通过筛选的训练图文，核对视频哈希、同 ID 音频 SHA、704×1280 首帧和原文，3 条通过 H3 记录读取。另查 5 份真实 BeatThis 记录，用其中 4 份同 ID 的真 caption 配合合成占位图检查节拍读取，未验证真实同组图片、音乐与动作的一致性。未执行 GPU 生成或 RL。
