"""Optional audio-clock sidecar for SOL61. No inferred action timestamps."""
import math
import re
from statistics import median


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def clock_from_record(raw, uid, split):
    """Read the BeatThis audio clock. Keep unknown tempo distinct from silence."""
    if (raw.get("schema") != "ms_beatthis_audio_clockonly_v1" or raw.get("clock") != "audio_only"
            or raw.get("id") != uid or raw.get("split") != split):
        raise ValueError("Wrong BeatThis record, id or split")
    digest = raw.get("audio_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Missing audio identity")
    meta = raw["actual_audio_metadata"]
    duration = meta["duration_seconds"]
    rate, n = meta["sample_rate"], meta["frames"]
    if (not _number(duration) or duration <= 0 or type(rate) is not int or rate <= 0
            or type(n) is not int or n <= 0 or abs(n/rate-duration) > 1/rate):
        raise ValueError("Inconsistent audio clock")
    beats, down = raw["beats"], raw["downbeats"]
    for seq in (beats, down):
        if (not isinstance(seq, list) or not all(_number(t) and 0 <= t < duration for t in seq)
                or seq != sorted(set(seq))):
            raise ValueError("Beat times must be strictly increasing seconds inside the clip")
    if not set(down).issubset(beats):
        raise ValueError("Downbeats must belong to the beat grid")
    bpm = 60 / median(b-a for a,b in zip(beats, beats[1:])) if len(beats) > 1 else None
    return dict(id=uid, split=split, audio_sha256=digest, duration_s=duration,
                beats_s=beats, downbeats_s=down, bpm=bpm, clock="audio_only",
                audio_video_alignment_verified=raw.get("audio_video_alignment_verified") is True,
                motions_on_beats_verified=raw.get("motions_on_beats_verified") is True)


def features(clock, seconds, *, width_s=.065):
    """Sample [beat, downbeat, phase sine/cosine, BPM/120] on a physical time grid.

    Return (features, valid). Phase interpolation only between observed beats.
    Times outside the song, including the H3 tail, are always masked.
    """
    import numpy as np
    t = np.asarray(seconds, dtype=np.float64)
    if (t.ndim != 1 or not len(t) or not np.isfinite(t).all() or (np.diff(t) <= 0).any()
            or not _number(width_s) or width_s <= 0):
        raise ValueError("Require increasing presentation times and positive width")
    result = np.zeros((len(t), 5), dtype=np.float32)
    if not clock or not clock["beats_s"]:
        return result, np.zeros(len(t), dtype=bool)
    valid = (t >= 0) & (t < clock["duration_s"])
    for col, name in enumerate(("beats_s", "downbeats_s")):
        if clock[name]:
            delta = np.min(np.abs(t[:, None] - np.asarray(clock[name])[None, :]), axis=1)
            result[:, col] = np.exp(-.5*(delta/width_s)**2)
    beats = clock["beats_s"]
    if len(beats) >= 2:
        inner = (t >= beats[0]) & (t <= beats[-1])
        phase = np.interp(t[inner], beats, np.arange(len(beats))) * (2*np.pi)
        result[inner, 2:4] = np.stack([np.sin(phase), np.cos(phase)], axis=-1)
        result[:, 4] = clock["bpm"]/120.
    result[~valid] = 0
    return result, valid
