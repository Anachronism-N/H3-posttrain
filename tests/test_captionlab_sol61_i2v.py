import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from captionlab.sol61_i2v import VERSION, prepare
from captionlab.sol61_pairs import ImageCaptionPairs
from captionlab.sol61_rhythm import clock_from_record, features
from scripts_omnidance.exp.ms.h3_video_infer import captions


def row(uid="caseA", split="train", gate=True, group=None):
    return dict(id=uid, split=split, gate=gate, source_group_id=group or hashlib.sha256(uid.encode()).hexdigest(),
                dance_style="unknown", caption_version=VERSION, gestures=[dict(s=1, **{"from":"w0e0", "to":"w0e2"})],
                motion_caption="Dance style: unknown\n  A wrist sweeps to frame left.  ")


def clock(uid="caseA"):
    return dict(id=uid, split="train", clock="audio_only", schema="ms_beatthis_audio_clockonly_v1",
                actual_audio_metadata=dict(sample_rate=24000, frames=121500, duration_seconds=5.0625),
                audio_sha256="a"*64, beats=[.25,.75,1.25,1.75], downbeats=[.25])


def archive(p, entries):
    with tarfile.open(p,"w") as t:
        for k,v in entries:
            item=tarfile.TarInfo(k)
            item.size=len(v)
            t.addfile(item, io.BytesIO(v))
    return p


def lines(p, items):
    p.write_text("".join(json.dumps(r)+"\n" for r in items),encoding="utf-8")
    return p


@pytest.fixture
def source(tmp_path):
    rows=[row(),row("caseB"),row("bad",gate=False),row("caseC",group=row("caseB")["source_group_id"])]
    images=tmp_path/"refs"
    images.mkdir()
    for r in rows:
        Image.new("RGB",(10,12),"blue").save(images/(r["id"]+".png"))
    caps=lines(tmp_path/"src",rows)
    beats=archive(tmp_path/"beats.tar",[("caseA/beats.json",json.dumps(clock()).encode())])
    return dict(captions=caps,split="train",sources=[images],kind="image",out=tmp_path/"out",
                limit=2,beat_paths=[beats],local_subset=True)


def test_pairs_sides_and_h3(source):
    report=prepare(**source)
    assert report["with_beats"]==1 and not report["official_caption_sha_match"]
    assert report["counts"]["gate_failed"]==report["counts"]["duplicate_video"]==1
    assert report["side_convention"]=="image_space"
    path=source["out"]/"pairs.jsonl"
    ds=ImageCaptionPairs(path)
    assert len(ds)==2 and all(set(p)=={"image","caption"} for p in ds)
    assert all(p["caption"]==row()["motion_caption"] for p in ds)
    labeled=ImageCaptionPairs(path,rhythm=True)
    assert {Path(p["image"]).stem for p in labeled if p["rhythm"]}=={"caseA"}
    h=captions(source["out"]/"h3_smoke.json",2)
    assert [p["caption"] for p in ds]==[a["motion_caption"] for a in h]
    with pytest.raises(FileExistsError):
        prepare(**source)


def test_require_beats_and_tampering(source):
    report=prepare(**dict(source,require_beats=True,limit=1))
    assert report["with_beats"]==1
    p=source["out"]/"pairs.jsonl"
    assert ImageCaptionPairs(p,rhythm=True)[0]["rhythm"]["bpm"]==120.
    p.write_text(p.read_text().replace("left","right"))
    with pytest.raises(ValueError,match="Pair/index"):
        ImageCaptionPairs(p,rhythm=True)[0]


def test_external_pair_no_index(tmp_path):
    im=tmp_path/"ex.png"
    Image.new("RGB",(8,9)).save(im)
    path=lines(tmp_path/"external.jsonl",[dict(image=im.name,caption="raw text")])
    assert ImageCaptionPairs(path)[0]==dict(image=str(im.resolve()),caption="raw text")


def test_declared_subset_and_shortage(source):
    with pytest.raises(ValueError, match="SHA256"):
        prepare(**dict(source,local_subset=False))
    with pytest.raises(ValueError, match="eligible"):
        prepare(**dict(source,require_beats=True))
    with pytest.raises(ValueError, match="Ambiguous"):
        prepare(**dict(source,sources=2*source["sources"]))
    assert not source["out"].exists()


@pytest.mark.parametrize("change", [dict(split="test"),dict(caption_version="other"),dict(gate="true")])
def test_bad_metadata(source,change):
    lines(source["captions"],[dict(row(),**change)])
    with pytest.raises(ValueError):
        prepare(**dict(source,limit=1))


def test_bad_video_hash_prevents_publication(source):
    v=archive(source["captions"].parent/"vid.tar",[("../caseA.mp4",b"wrong")])
    with pytest.raises(ValueError,match="video SHA"):
        prepare(**dict(source,kind="video",sources=[v],limit=1))
    assert not source["out"].exists()


def test_mismatched_beat_identity(source):
    archive(source["beat_paths"][0],[("caseA/beats.json",json.dumps(clock("other")).encode())])
    with pytest.raises(ValueError,match="mismatch"):
        prepare(**source)


def test_clock_features():
    c=clock_from_record(clock(),"caseA","train")
    f,v=features(c,[-.01,.25,.50,1.75,5.0,5.07])
    assert f.shape==(6,5) and np.allclose(f[1],[1,1,0,1,1])
    assert np.allclose(f[2,2:4],[0,-1])
    assert v.tolist()==[False,True,True,True,True,False]
    assert not f[~v].any()
    assert not features(None,[.1,.2])[1].any()
    empty=clock_from_record(dict(clock(),beats=[],downbeats=[]),"caseA","train")
    assert empty["bpm"] is None and not features(empty,[0])[0].any()


@pytest.mark.parametrize("change", [dict(beats=[.75,.25]),dict(beats=[.25,.25]),
                                     dict(downbeats=[.5]),dict(beats=[.25,5.2]),dict(split="val")])
def test_clock_validation(change):
    with pytest.raises(ValueError):
        clock_from_record(dict(clock(),**change),"caseA","train")


def test_adapter_masks_and_gradients():
    import torch
    from captionlab.sol61_adapter import VideoRhythmAdapter
    model=VideoRhythmAdapter(6)
    x=torch.ones(5,6)
    slots=torch.tensor([-1,0,1,1,2])
    feats=torch.rand(3,5)
    valid=torch.tensor([True,True,False])
    y=model(x,feats,valid,slots)
    assert torch.equal(x,y)
    y.sum().backward()
    assert model.proj[-1].weight.grad.abs().sum()>0
    with torch.no_grad():
        model.proj[-1].weight.add_(model.proj[-1].weight.grad*.05)
    z=model(x,feats,valid,slots)
    assert torch.equal(z[[0,4]],x[[0,4]]) and torch.equal(z[2],z[3])
    assert not torch.equal(x,z)
