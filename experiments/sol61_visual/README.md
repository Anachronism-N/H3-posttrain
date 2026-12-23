# SOL61 长段落的视觉补充和指代校对

保留 SOL61 原句及动作密度。把“画面里发生了什么”和“原文何处应该补充”分开做，保留逐条拒绝记录。此程序生成实验候选，不修改 HF 或默认训练入口，不需要额外训练。没有真实 397B 质量分数。

## 设计依据

- [H3 博客](https://minimax.cn/blog/minimax-h3)介绍了涵盖上下文与音视频关系的密集描述。平均约 4K token 是综合表征的统计量，不能直接推断 5 秒动作段落的最佳长度。[官方写作指南](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md)强调按播放顺序描述。[本项目 H3 包装](../../scripts_omnidance/exp/ms/h3_video_only.py)把原始编舞放进单镜头 detailed_description。
- [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)支持多图和视频。这里用多张编号 JPEG 保持证据帧可追溯。确保服务启用视觉、支持多图。按 81 帧的样本，单请求最多 21 张图，服务需要容纳这些图像和 JSON。
- [历史复盘 §9–10](https://github.com/Anachronism-N/H3-posttrain/blob/50ac71158655f0139eb3bb1384152356fa41b7e0/notes/30_motionscript_caption_pipeline_qwen35_and_quality_review_20261106.md)按模板化指标将当时约 97% 的训练结果判为近直译。这个比例不衡量幻觉。现在保留 SOL61 英文，只把必要的事件日志用于定位。

## 从源事件找句子

[数据版本](https://huggingface.co/datasets/avagelion/dance-data/tree/a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d)的原始包有逐事件支持帧，不能直接将 w1e0 当成全局事件序号。按事件起止中点分配到 plan.windows 的左闭右开窗口，去掉空窗，再按 start、end、原文排序。这是从数据推断的规则。每个片段都严格复核窗边界、中文事件逐行内容、SOL61 的连续覆盖及视频哈希。任何不一致都不使用该映射。句子的证据是所引用事件的帧集合，起止包络中间可能有空帧。相同事件文本的具体绑定仍依赖排序假设。

| 验证样本 | 选择 | 通过原筛选且还原成功 | 句数 | 原窗口宽度中位数 | 事件证据起止跨度中位数 |
|---|---:|---:|---:|---:|---:|
| 发现排序规则的 6 包 | 300 | 299 | 1,573 | 2.16 s | 1.00 s |
| 再核验的 7 包 | 342 | 340 | 1,772 | 2.16 s | 1.00 s |

[分包和完整汇总](alignment.json)按 val 过滤，3 条原 gate 未通过。第二组 27,540 帧中有 18,553 帧只属于一句，5,847 帧有多句，3,140 帧无直接证据。样本按包选择，未做全库随机抽样。来源结构还原不能证明原文正确、动作峰值或音乐对齐。没有把这些 val 样本当训练指令。

## 候选编辑

1. 模型只看按时间排列的编号画面，从身体朝向、手与身体关系、躯干侧倾和可见双脚间距中选至多四个状态。默认每四帧附近选一帧，优先选择唯一关联到某一句的画面。
2. 若对应多句或无直接事件则不写入。另开无历史上下文的请求，只给局部连续帧和问题类别，隐藏首轮答案及原文。中心帧和至少一个相邻帧必须支持相同状态。两次使用同一个模型仍可能共享偏差。
3. 文字编辑请求选择句号编号、原文中唯一的动作短语及当帧活动事件 ID。程序只允许在分句末尾附加受控的 with 短语。指代修订另外要求提供能定位的上文引用，只接受有限的名词短语替换，禁止猜测解剖学左右。若需真正隔离文字条件，用 --text-only 单独运行。
4. 复核请求查看修改位置和相关密集帧，若缺乏同时性、重复、角色不明或语法不自然应拒绝。通过的补丁如有重叠、重复使用同一事实或时序相反则回退。保留原文和候选，输出的字符偏移是 Python 字符索引，基于未修改全文。即使所有协议通过，子句语义关联也仍需抽查。

暂不从静态姿态推断完整转身、接触、脚步次数、音乐重音。对没有直接支撑的新动作保留观察记录，未来可通过前后两条可靠动作及连续画面单独验证插入位置。固定短语的表达多样性有限。语言阶段优先修复代词，未做自由段落重写。

## 节点试跑

在仓库根目录使用 Python 3.10+、近期 ffmpeg、captionlab/requirements-cpu.txt。DATA 指向上述 HF 快照本地目录。先取前一阶段 [image + caption](../sol61_i2v/README.md) 选出的 train ID，使用无重复的小列表。原视频、原始包和 caption 按 ID 关联，tar 编号彼此没有对应关系。

```bash
export REV=a7c7ecae5fca86830ec8526d06ddbe9eab1c4e5d
export DATA="$PWD/.sol61-i2v/data"
export RUN="$PWD/.sol61-i2v/edit-pilot"
mkdir -p "$RUN"
hf download avagelion/dance-data --repo-type dataset --revision "$REV" --local-dir "$DATA" \
  manifests/original_MS_221887_source_manifest.jsonl sol61_captions/train_captions.jsonl \
  ms_original_planner_dataset_v1/train.jsonl videos_tars/part_0000.tar
python -m captionlab.sol61_i2v --captions "$DATA/sol61_captions/train_captions.jsonl" \
  --split train --videos "$DATA/videos_tars/part_0000.tar" --limit 8 --out "$RUN/base"
python -c 'import json,sys;print("\n".join(json.loads(x)["id"] for x in sys.stdin))' < "$RUN/base/index.jsonl" > "$RUN/ids"
export INDEX="$DATA/manifests/original_MS_221887_source_manifest.jsonl"
python -m captionlab.sol61_anchors --split train --manifest "$INDEX" --ids "$RUN/ids" --list-packs > "$RUN/packs"
while read -r pack; do
  hf download avagelion/dance-data --repo-type dataset --revision "$REV" --local-dir "$DATA" "$pack"
done < "$RUN/packs"
python -m captionlab.sol61_anchors --split train --manifest "$INDEX" --ids "$RUN/ids" \
  --captions "$DATA/sol61_captions/train_captions.jsonl" --ms "$DATA/ms_original_planner_dataset_v1/train.jsonl" \
  --packs "$DATA/raw_motionscript_packs" --out "$RUN/anchors"
python -m captionlab.sol61_edit --anchors "$RUN/anchors" --videos "$DATA/videos_tars/part_0000.tar" --out "$RUN/offline"
```

最后一步只解码、校验和输出帧对应关系。先检查 _report.json 和离线结果。使用验证集复算表格时，按 alignment.json 将两组 tar 分目录运行 sol61_anchors，改用 val 的两个 JSONL 与 --split val，省略 --ids 即可。

仅对自己的授权推理服务设置完整接口 URL。默认模型服务名 Qwen3.5-397B-A17B，可指定 --model 覆盖。可选密钥通过 SOL61_VLM_KEY 提供。视觉分支会把样本帧和文字发送到显式指定的服务。文字分支本地仍检查视频，不发送图片。输出目录必须是新路径。

```bash
export VLM=http://127.0.0.1:8000/v1/chat/completions
python -m captionlab.sol61_edit --anchors "$RUN/anchors" --videos "$DATA/videos_tars/part_0000.tar" \
  --text-only --endpoint "$VLM" --out "$RUN/text"
python -m captionlab.sol61_edit --anchors "$RUN/anchors" --videos "$DATA/videos_tars/part_0000.tar" \
  --endpoint "$VLM" --out "$RUN/visual"
python -m pytest -q -c captionlab/pytest.ini
```

每段输出 original、reference_only、visual_only、combined、accepted、trace 等字段。第一轮先独立核验 100 段，多分片覆盖遮挡、重复、转身、全身和半身。抽查每条新增事实的可见性、所选子句、指代是否唯一、原动作有无误删，同时核查未改写样本的漏检率。分别统计每百条新增事实错误数、事实为真但挂错位置的比例、错误指代数、有效新增动作数、拒绝率。分母写清楚，不允许靠全部弃答取得高精度。

对 H3 固定图、种子、生成时长，比较原文、只做文字校对、仅补视觉、联合修改。另以整段自由改写为对照，长度记录为协变量。仅对共同动作评价保留率，新增动作单独评分。最后单独评估实际音乐规划器的输出，视觉补标只用于离线构建训练指令。训练用生成视频重新提取动作时刻，不能沿用源视频帧号来规定落拍。
