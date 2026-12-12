"""Optional EgoGPT caption stage for native Jake files. No question input, no API."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
from build_egogpt_memory import CHECKPOINT, PROMPT, ROOT, WEIGHTS, decode, load_model

from egomemory.egolifeqa import day_number, seconds, stamp
from egomemory.official_egorag import REVISION, digest, write_json


def source_plan(paths):
    seen = set()
    for source in sorted(paths):
        day = day_number(source.split("/")[1])
        code = Path(source).stem.split("_")[-1]
        relative = int(code[-2:]) / 20
        if relative >= 1:
            raise ValueError(f"Invalid Jake frame offset {code}")
        begin = seconds(code)
        start, end = begin + int(relative > 0), (begin // 30 + 1) * 30
        if start >= end or (day, start) in seen:
            continue
        seen.add((day, start))
        yield {
            "day": day,
            "start": start,
            "end": end,
            "id": f"DAY{day}-{code}-{stamp(end)}",
            "source": source,
            "offset": begin + relative,
        }


def segment(path, plan):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) <= 0:
            raise ValueError(f"Unreadable video {path}")
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    start = plan["start"] - plan["offset"]
    end = min(duration, plan["end"] - plan["offset"])
    if not 0 <= start < end <= start + 30.001:
        raise ValueError(f"No usable media in {path.name}")
    return start, end


def merge(source, output, plans, key):
    """Publish only after every caption is present. Never append human subtitles."""
    rows = []
    for plan in plans:
        record = json.loads(
            (output / "parts" / key / (plan["id"] + ".json")).read_bytes()
        )
        if (
            record["id"] != plan["id"]
            or record["source"] != plan["source"]
            or record["config"] != key
            or not record["text"].strip()
        ):
            raise ValueError(f"Wrong cached caption for {plan['id']}")
        cue = {
            "kind": "visual",
            "cue": plan["id"],
            "text": record["text"],
            "translation": "",
            "start_ms": plan["start"] * 1000,
            "end_ms": plan["end"] * 1000,
        }
        rows.append(dict(**plan, cues=[cue]))
    output.mkdir(parents=True, exist_ok=True)
    temp = output / "clips.tmp"
    temp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8"
    )
    temp.replace(output / "clips.jsonl")
    for name in ("inventory.json", "public.jsonl"):
        shutil.copyfile(source / name, output / name)
    write_json(
        output / "caption_config.json",
        {"config": key, "count": len(rows), "revision": REVISION},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake")
    p.add_argument("--egolife", type=Path, default=ROOT.parent / "EgoLife")
    p.add_argument("--videos", type=Path)
    p.add_argument("--output", type=Path, default=ROOT / ".official-cache/jake-model")
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument(
        "--whisper-path", type=Path, default=Path.home() / ".cache/whisper/large-v3.pt"
    )
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--port-base", type=int, default=12356)
    p.add_argument("--limit", type=int)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-media", action="store_true")
    mode.add_argument("--merge", action="store_true")
    args = p.parse_args()
    if (
        args.output.resolve() == args.root.resolve()
        or not 0 <= args.shard < args.shards
    ):
        p.error("Use a separate model directory and valid shard")
    if args.limit is not None and args.limit < 1:
        p.error("Limit must be positive")
    inv = json.loads((args.root / "inventory.json").read_bytes())
    from download_egolifeqa import EXPECTED

    if digest(inv) != EXPECTED:
        raise ValueError("Wrong dataset inventory or video paths")
    plans = list(source_plan(inv["videos"]))
    key = digest(
        [
            PROMPT,
            REVISION,
            inv["version"],
            args.checkpoint,
            WEIGHTS if args.checkpoint == CHECKPOINT else None,
            "jake-relative-20fps-v1",
        ]
    )
    if args.merge:
        if args.limit or len(plans) != 6263:
            p.error("Merge requires the complete inventory")
        merge(args.root, args.output, plans, key)
        print("Merged", len(plans), "model-only captions")
        return
    model = None
    for i, row in enumerate(plans[args.shard :: args.shards][: args.limit]):
        video = (args.videos or args.root / "videos") / row["source"]
        start, end = segment(video, row)
        if args.check_media:
            media = decode(video, start, end)
            print(
                row["id"],
                len(media["timestamps"]),
                len(media["audio"]),
                media["missing_audio"],
            )
            continue
        dest = args.output / "parts" / key / (row["id"] + ".json")
        with video.open("rb") as stream:
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
        if (
            dest.exists()
            and json.loads(dest.read_bytes())["source_hash"] == h.hexdigest()
        ):
            continue
        if model is None:
            model = load_model(
                args.egolife.resolve(),
                args.checkpoint,
                args.whisper_path,
                port=args.port_base + args.shard,
            )
        import torch

        started = time.perf_counter()
        with torch.inference_mode():
            text = model.inference_video(str(video), 0, start, end, PROMPT)
        if not text or not text.strip():
            raise ValueError(f"No caption for {row['id']}")
        media = model.media
        frame_times = [row["offset"] + t for t in media["timestamps"]]
        if any(t < row["start"] - 1e-5 or t >= row["end"] for t in frame_times):
            raise ValueError("Decoded frames outside source")
        write_json(
            dest,
            {
                "config": key,
                "checkpoint": args.checkpoint,
                "id": row["id"],
                "source": row["source"],
                "source_hash": h.hexdigest(),
                "text": text.strip(),
                "missing_audio": media["missing_audio"],
                "frame_idx": media["frame_idx"],
                "frame_times": frame_times,
                "elapsed_s": round(time.perf_counter() - started, 2),
            },
        )
        del media, model.media
        print(i + 1, row["id"], flush=True)


if __name__ == "__main__":
    main()
