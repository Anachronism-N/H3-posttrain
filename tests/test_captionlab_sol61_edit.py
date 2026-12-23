"""Synthetic source joins, reference edits, and mocked visual verification."""
from unittest.mock import patch as mocked

import pytest

from captionlab.sol61_anchors import align
from captionlab.sol61_edit import client, patch, render, run, schedule

BASE = "Dance style: unknown\nOne hand rises. The other follows."
REF = dict(kind="reference", s=2, quote="The other follows", old="The other",
           new="The other hand", antecedent_s=1, antecedent="One hand")
VIS = dict(kind="visual", s=1, quote="One hand rises", fact=0, event_ref="w0e0")
OBS = dict(frame=0, group="facing", state="front")


def inputs():
    key = dict(id="case1", split="train")
    sha = "1"*64
    pts = [i/16 for i in range(9)]
    def event(i, word, a, b):
        return dict(event_id=str(i), start=pts[a], end=pts[b], text=word,
                    support=dict(frame_indices=list(range(a, b+1)), times=pts[a:b+1]))
    row = dict(**key, motion_caption=BASE, source_group_id=sha, dance_style="unknown",
               caption_version="sol61_choreo_text_v2", gate=True, sents=2,
               gestures=[{"s":1,"from":"w0e0","to":"w0e1"},{"s":2,"from":"w1e0","to":"w1e0"}])
    ms = dict(**key, source_group_id=sha, video_sha256=sha,
              target_windows=[dict(start=0., end=.25, caption="A。 B。"),
                              dict(start=.31, end=.5625, caption="C。")])
    raw = dict(manifest=dict(**key, times=pts, frame_indices=list(range(9)), frame_count=9,
                             video_sha256=sha),
               plan=dict(**key, source_video_sha256=sha,
                         windows=[dict(start=0.,end=.25),dict(start=.25,end=.31),dict(start=.31,end=.5625)]),
               draft=dict(**key, source=dict(video_sha256=sha),
                          events=[event(0,"B。",0,3),event(1,"A。",0,3),event(2,"C。",5,8)]))
    return row, ms, raw


def test_source_order_and_empty_window():
    packet = align(*inputs())
    assert packet["sentences"][0]["events"][0]["raw_id"] == "1"
    assert packet["sentences"][1]["support_s"] == [.3125, .5]
    assert schedule(packet)[1][4] == []


@pytest.mark.parametrize("bad", ["group", "text", "window", "gap", "frames", "split", "body"])
def test_source_fails_closed(bad):
    c, m, r = inputs()
    if bad == "group":
        m["video_sha256"] = "2"*64
    elif bad == "text":
        m["target_windows"][0]["caption"] = "B。 A。"
    elif bad == "window":
        m["target_windows"][0]["start"] = .001
    elif bad == "gap":
        c["gestures"][0]["to"] = "w0e0"
    elif bad == "frames":
        r["draft"]["events"][0]["support"]["frame_indices"] = [1,2,3]
    elif bad == "split":
        r["plan"]["split"] = "test"
    else:
        c["motion_caption"] = BASE.replace(". The", ", the")
    with pytest.raises(ValueError):
        align(c, m, r)


def mock_ask(stage, instruction, data, frames):
    if stage == "observe":
        assert "sentences" not in data
        return {"facts":[OBS]}
    if stage == "verify":
        assert "sentences" not in data and "claim" not in data and "state" not in data
        return {"votes":[dict(frame=i,state="front") for i in [0,1]]}
    if stage == "edit":
        return {"edits":[VIS, REF]}
    return {"reviews":[dict(id=e["id"],decision="accept") for e in data["proposals"]]}


def test_preserves_original_and_renders_local_edits():
    def ask(stage, instruction, data, frames):
        if stage == "review":
            assert 0 in frames
        return mock_ask(stage, instruction, data, frames)
    result = run(align(*inputs()), ask)
    assert result["original"] == BASE
    assert result["visual_only"] == BASE.replace("rises", "rises, with the dancer facing forward")
    assert result["reference_only"] == BASE.replace("other", "other hand")
    assert result["combined"] == result["visual_only"].replace("other", "other hand")
    assert result["candidate_only"] and not result["human_reviewed"]


@pytest.mark.parametrize("bad", ["missing", "overlap", "unknown", "one_frame",
                                 "wrong_center", "bad_s", "bad_event", "stale", "conflict", "veto"])
def test_visual_failures_retain_original(bad):
    packet = align(*inputs())
    if bad == "overlap":
        packet["sentences"][1]["frames"].extend([0,1])
    def ask(stage, instruction, data, frames):
        if stage=="observe" and bad=="missing":
            return {"facts":[dict(OBS, frame=555)]}
        if stage=="verify" and bad in {"unknown","one_frame","wrong_center"}:
            return {"votes":[dict(frame=i, state="unknown" if bad=="unknown" else "front")
                             for i in {"unknown":[0,1], "one_frame":[0], "wrong_center":[1,2]}[bad]]}
        if stage=="edit":
            e = dict(VIS)
            if bad == "bad_s":e.update(s=2,quote="The other follows")
            if bad == "bad_event":e.update(event_ref="w1e0")
            if bad == "stale":e.update(quote="One hand drops")
            return {"edits":[e,e] if bad=="conflict" else [e]}
        if stage=="review" and bad=="veto":
            return {"reviews":[dict(id=0,decision="unclear")]}
        return mock_ask(stage,instruction,data,frames)
    assert run(packet, ask)["combined"] == BASE


@pytest.mark.parametrize("replacement", ["the right hand", "the left hand", "the first knee",
                                        "The other hand then spins", "the same hand twice"])
def test_no_invented_side_or_action(replacement):
    with pytest.raises(ValueError):
        patch(align(*inputs()), dict(REF,new=replacement), {})


def test_text_blind_and_stale_replay():
    def ask(stage, instruction, data, frames):
        assert stage in {"edit", "review"} and not frames and not data["facts"]
        return mock_ask(stage,instruction,data,frames)
    result = run(align(*inputs()),ask,text_only=True)
    assert len(result["accepted"]) == 1
    with pytest.raises(ValueError):
        render(BASE.replace("follows", "stops"), result["accepted"])


def test_http_multiframe_contract():
    with mocked("requests.post") as post:
        post.return_value.json.return_value = {"choices":[dict(finish_reason="stop",message={"content":'{"facts":[]}'})]}
        ask = client("http://localhost:9000/v1/chat/completions","qwen",[b"a",b"b"],[0,.0625])
        assert ask("observe","inspect",{},[0,1]) == {"facts":[]}
        data = post.call_args.kwargs["json"]["messages"][-1]["content"]
        assert data[1]["text"]=="Frame 0 at 0.0000s" and data[3]["text"]=="Frame 1 at 0.0625s"
        assert data[4]["image_url"]["url"].startswith("data:image/jpeg;base64,")
