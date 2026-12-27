# PE-Lite v2.1

English dance descriptions and zero-based inclusive event ranges, using a single Qwen3.8-Flash endpoint. Run on 81-frame, 704 × 1280, 16 fps RGB clips with matching full MS4.2 and DWPose 134 data. No music or reference labels are supplied. See [schema](dance_pe/README.md). This package includes the preceding PE-Lite implementations. The standalone patch applies to H3-posttrain at commit 2c5ebf8, branch codex/pe34-evidence. Use a clean base rather than stacking earlier patches.

## Running on a node

Python 3.10+, NumPy, Pillow >=10.1, FFmpeg and an OpenAI-style model server are required. The server must handle JSON-object output, at least 18 images per prompt and chat_template_kwargs.enable_thinking. Allow space for long completions in the context limit. Some servers do not honor a thinking budget. Verify the usage returned by your deployment.

```bash
python3 -m pip install numpy 'Pillow>=10.1'
python3 -m unittest discover -s tests -p 'test_dance*.py'
export PE_BASE_URL=http://127.0.0.1:8000/v1
export PE_MODEL=qwen3.8-flash
export MS=/data/ms4-full.jsonl
export VIDEO=/data/video
export POSE=/data/pose
python3 -m dance_pe.batch --lite21 --ms "$MS" --poses "$POSE" --videos "$VIDEO" \
  --out run21 --workers 3 --request-workers 6
python3 -m dance_pe.speed_report run21
```

Supply PE_LOCAL_KEY privately when needed. For the Beijing cloud endpoint unset PE_BASE_URL and PE_MODEL and configure DASHSCOPE_API_KEY privately. Cloud runs send video frames and text to the provider and incur charges. Do not store secrets with the code or data. The experiment used 16 fps on every source, and no translation. To reproduce the v2 baseline use --lite2-thinking with a separate output directory.

Do not run two processes on the same shard in the same output directory. Assign distinct --rank / --shards combinations for distributed jobs. Check failures, final row counts and IDs before using the output. Use identical arguments to resume a failed job. A failed Lite 2.1 shard leaves an incomplete file. Do not consume a previous successful shard in place of the last failed attempt. Limit and ID subsets use separate manifest names. For reproducible offline replay copy only each data/ID/calls folder into a new output root, preserve all original inputs, endpoint, model, image processing libraries and decoder, then set PE_OFFLINE=1. A cached final.json bypasses replay. Never combine results from different models in the same directory.

## What runs

1. Rebuild the v2 thinking baseline in six 13/14-frame windows using two independent visual readings per window, fusion with up to two context frames, English MS4.2 and projected pose hints, then one constrained grammar check. Only the six baseline fusions request thinking. Schema exhaustion can fall back to direct fusion for one window. Transport or inspection failures do not use that fallback.
2. Review full-frame RGB and captions per window. Validate proposed local substitutions against immutable cue text. For valid candidates request an independent image comparison at a second resolution with deterministic randomized A/B order and an abstain option. The judge receives no proposal rationale.
3. Select hand, prop and body orientation questions using the original cue text. Show only the requested intervals and field names to the independent visual observer. It sees up to 15 selected frames per call. The main visual check still sees every frame. For clips with evidence, one text call proposes minimal phrase repairs. Constrained rules can also weaken specific predicates when the independent observations do not establish a named shape, clasp or wrist crossing.
4. Resolve overlapping edits on immutable source offsets. Check provenance, timing, vocabulary, total changes, occluded profiles and the survival of dynamic turns. Prevent questionable stepping/support side flips when lower-limb chains are missing, switch screen order, overlap, jump or remain static. A leg edit cannot silently change a separate head-direction clause. A rejected edit leaves the prior wording intact, even if the prior wording is wrong.

All new model stages request thinking. The Beijing API budget per thinking call is 3,300 tokens. The local implementation uses the server's chat-template flag. Compare end-to-end throughput with fresh complete runs on the node. The included lite2_benchmark measures paired fusion requests only. Do not estimate batch wall time by adding parallel request times.

## Output and limitations

Inspect captions-*.jsonl and failures-*.jsonl, then data/ID/base21.json, measure21.json, edits21.json, receipts.json, timing.json and final.json. base21.json is the v2 draft before local edits. Each final event links to accepted edit indices. The v2 audit2.json describes only baseline grammar. Risks are inherited from the baseline and flags are heuristic. Empty flags do not certify factuality. Edits do not alter frame ranges or add omitted intervals. Crossings, occluded subjects, mis-tracked dancers, clause agreement, image-quality wording and unsupported contacts can still be wrong. No rule depends on a particular clip ID, score or reference action. The supplied experiments are development results, not an independent held-out evaluation.
