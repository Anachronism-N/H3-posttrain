"""Single-pass generation through an explicitly configured OpenAI-compatible server."""

import argparse
import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dance_pe.model import save

SKILLS = (
    Path(__file__).resolve().parents[2] / "experiments" / "dance_pe_fast" / "skills"
)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


class InvalidObservation(ValueError):
    """A fixed extractor failed output validation after the allowed retry."""


def request(
    prompt,
    validate,
    cache,
    folder=None,
    frames=(),
    *,
    text_only=False,
    fixed=False,
    detail_jpegs=None,
):
    endpoint = os.environ["PE_BASE_URL"].rstrip("/") + "/chat/completions"
    model = os.environ["PE_MODEL"]
    content = [{"type": "text", "text": prompt}]
    for n in frames:
        if type(n) != int or not 0 <= n <= 80:
            raise ValueError("Invalid frame index")
        image = (
            detail_jpegs[n]
            if detail_jpegs and n in detail_jpegs
            else (folder / f"{n}.jpg").read_bytes()
        )
        encoded = base64.b64encode(image).decode()
        content.extend(
            [
                {"type": "text", "text": f"F{n}"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + encoded},
                },
            ]
        )
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"},
    }
    # Hash the complete decoding policy, including fallbacks. No key or image
    # bytes are stored in the receipt. Pin a new revision for a weight change.
    if fixed:
        attempts = [
            dict(temperature=0, seed=100, max_tokens=768),
            dict(temperature=0.1, seed=101, max_tokens=1024),
        ]
    elif text_only:
        attempts = [dict(temperature=0.2 if i else 0, max_tokens=800) for i in range(4)]
    else:
        attempts = [
            dict(temperature=0.1, seed=100 + i, max_tokens=512 + 160 * i)
            for i in range(4)
        ]
    digest = hashlib.sha256(
        json.dumps(
            [endpoint, body, text_only, attempts, os.getenv("PE_REVISION", "")]
        ).encode()
    ).hexdigest()
    path = cache / (digest + ".json")
    if path.exists():
        receipt = load(path)
        validate(receipt["result"])
        return receipt
    if os.getenv("PE_OFFLINE") == "1":
        # Pre-policy caches are only trustworthy for explicit legacy replay.
        if not fixed and not os.getenv("PE_REVISION"):
            old = hashlib.sha256(
                json.dumps([endpoint, body, text_only]).encode()
            ).hexdigest()
            if (cache / (old + ".json")).exists():
                receipt = load(cache / (old + ".json"))
                validate(receipt["result"])
                return receipt
        raise RuntimeError("Offline cache miss")
    headers = {"Content-Type": "application/json"}
    if os.getenv("PE_LOCAL_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["PE_LOCAL_KEY"]
    start = time.monotonic()
    for i, settings in enumerate(attempts):
        body.update(settings)
        req = urllib.request.Request(
            endpoint, data=json.dumps(body).encode(), headers=headers
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as f:
                response = json.load(f)
            choice = response["choices"][0]
            try:
                if choice["finish_reason"] != "stop":
                    raise ValueError("Incomplete generation")
                result = json.loads(choice["message"]["content"])
                validate(result)
            except (ValueError, TypeError, KeyError, IndexError) as problem:
                if fixed and i + 1 == len(attempts):
                    raise InvalidObservation(str(problem)) from problem
                raise
            usage = response["usage"]
            if type(usage["completion_tokens"]) != int:
                raise ValueError("Missing token count")
        except (ValueError, TypeError, IndexError, KeyError, OSError) as exc:
            if i + 1 == len(attempts) or (
                isinstance(exc, urllib.error.HTTPError)
                and exc.code < 500
                and exc.code not in (408, 429)
            ):
                raise
            time.sleep(2**i)
            continue
        receipt = {
            "result": result,
            "usage": usage,
            "attempt": i + 1,
            "decode": settings,
            "seconds": time.monotonic() - start,
            "key": digest,
        }
        save(path, receipt)
        return receipt


def validate_caption(result):
    if (
        not isinstance(result, dict)
        or set(result) != {"caption"}
        or not isinstance(result["caption"], str)
        or not result["caption"].strip()
    ):
        raise ValueError("Expected one nonempty caption")


def generate(folder, skill, cache):
    info = load(folder / "input.json")
    prompt = (
        skill
        + "\nPose suggestions [start, end, cue]. Anatomical track labels can swap.\n"
        + json.dumps(info["hints"])
    )
    receipt = request(prompt, validate_caption, cache, folder, info["frames"])
    return {
        "caption": receipt["result"]["caption"],
        **{k: info[k] for k in ("video_sha256", "pose_sha256") if k in info},
        "tokens": receipt["usage"]["completion_tokens"],
        "cap": receipt,
    }


def validate_ids(ids):
    if (
        not ids
        or len(set(ids)) != len(ids)
        or any(not re.fullmatch("[A-Za-z0-9_-]+", s) for s in ids)
    ):
        raise ValueError("Provide unique clip IDs")


def batch(ids, worker, workers):
    validate_ids(ids)
    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(ids, pool.map(worker, ids), strict=True))


def arguments(description):
    p = argparse.ArgumentParser(description=description)
    for name in ("ids", "inputs", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    return p


def main():
    p = arguments(__doc__)
    p.add_argument("--skill", type=Path, default=SKILLS / "caption" / "r5.md")
    args = p.parse_args()
    skill = args.skill.read_text()
    rows = batch(
        args.ids.read_text().split(),
        lambda s: generate(args.inputs / s, skill, args.out / "cache"),
        args.workers,
    )
    save(args.out / "captions.json", rows)


if __name__ == "__main__":
    main()
