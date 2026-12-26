#!/usr/bin/env bash
set -euo pipefail
# Run from the H3-posttrain repository root with the existing patched H3 environment.
: "${KIT:?Set KIT to the unzipped PE3-pilot directory}"
: "${OUT:?Set OUT to an experiment directory}"
: "${WEIGHTS:?Set WEIGHTS to the H3 Ref2VA model root}"
case "${1:-pilot}" in
  pilot)
    python -m video_rsi.action_pilot generate "$OUT/smoke" --bundle "$KIT/bundle" --case 148 --context short --weights "$WEIGHTS" --seeds 42
    ;;
  actions)
    for n in 148 197 143 168 123 198; do
      for context in short dense; do
        python -m video_rsi.action_pilot generate "$OUT/actions" --bundle "$KIT/bundle" --case "$n" --context "$context" --weights "$WEIGHTS" --seeds 42 43
      done
    done
    ;;
  clock)
    python -m video_rsi.rollout "$KIT/clock" "$OUT/clock" --weights-root "$WEIGHTS" --seeds 42 43
    python -m video_rsi.review "$OUT/clock"
    ;;
  score)
    : "${SCAIL:?Set SCAIL to the DWPose model root}"
    python -m video_rsi.action_pilot evaluate "$OUT/actions" --scail "$SCAIL"
    python -m video_rsi.evaluate "$OUT/clock" --scail "$SCAIL"
    ;;
  *) echo 'Use pilot, actions, clock or score' >&2; exit 2;;
esac
