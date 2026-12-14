"""Offline, local EgoGPT video evidence + final answer on a frozen Jake search run."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from build_egogpt_memory import CHECKPOINT, ROOT, WEIGHTS, decode, load_model
from caption_jake_egogpt import segment, source_plan
from download_egolifeqa import EXPECTED

from egomemory.jake_videoqa import (
    LocalAnswer,
    answer_video,
    load_frozen,
    merge_parts,
    part_key,
    verify_reads,
)
from egomemory.official_egorag import digest, upstream, write_json


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare_media(video_root, plan, model=None, prompt=None):
    path = video_root / plan["source"]
    start, end = segment(path, plan)
    checksum = file_hash(path)
    started = time.perf_counter()
    if model is None:
        media = decode(path, start, end)
        text = None
    else:
        import torch

        with torch.inference_mode():
            text = model.inference_video(str(path), 0, start, end, prompt)
        media = model.media
        del model.media
    trace = {
        "id": plan["id"],
        "source_hash": checksum,
        "frame_times": [plan["offset"] + t for t in media["timestamps"]],
        "frame_idx": media["frame_idx"],
        "missing_audio": media["missing_audio"],
        "samples": len(media["audio"]),
        "ms": round((time.perf_counter() - started) * 1000),
    }
    verify_reads([plan], [trace], "video")
    return text, trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake")
    p.add_argument("--retrieval", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--egolife", type=Path, default=ROOT.parent / "EgoLife")
    p.add_argument("--mode", choices=["video", "captions"], default="video")
    p.add_argument("--videos", type=Path)
    p.add_argument("--checkpoint", default=CHECKPOINT)
    p.add_argument(
        "--whisper-path", type=Path, default=Path.home() / ".cache/whisper/large-v3.pt"
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--port-base", type=int, default=12456)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--merge", action="store_true")
    group.add_argument("--check-media", action="store_true")
    group.add_argument("--plan", action="store_true")
    group.add_argument(
        "--fetch-selected",
        action="store_true",
        help="Download only this shard's selected Jake sources from the pinned dataset",
    )
    args = p.parse_args()
    if not 0 <= args.shard < args.shards or (args.limit is not None and args.limit < 1):
        p.error("Invalid shard or limit")
    if args.merge and (args.limit or args.shards != 1):
        p.error("Run --merge once without --limit or sharding")
    if args.output.resolve() in {args.retrieval.resolve(), args.root.resolve()}:
        p.error("Use a separate output directory")
    if args.mode != "video" and (args.check_media or args.fetch_selected):
        p.error("Only video evidence mode reads media")
    inv = json.loads((args.root / "inventory.json").read_bytes())
    if digest(inv) != EXPECTED:
        raise ValueError("Wrong public inventory")
    meta, jobs, table = load_frozen(
        args.root,
        args.retrieval,
        list(source_plan(inv["videos"])),
        allow_preview=args.limit is not None and not args.merge,
    )
    videos = args.videos or args.root / "videos"
    model_id = (
        CHECKPOINT + "@" + WEIGHTS
        if args.checkpoint == CHECKPOINT
        else "local-" + digest(args.checkpoint)[:16]
    )
    if args.merge:
        merge_parts(jobs, table, meta, args.output, args.mode, model_id)
        print("Verified and merged", len(jobs), "questions")
        return
    jobs = jobs[args.shard :: args.shards][: args.limit]
    unique = {e["id"]: table[e["id"]][0] for _, row in jobs for e in row["evidence"]}
    print(
        "Questions",
        len(jobs),
        "unique clips",
        len(unique),
        "video calls",
        sum(len(row["evidence"]) for _, row in jobs) if args.mode == "video" else 0,
        flush=True,
    )
    if args.plan:
        return
    if args.fetch_selected:
        from huggingface_hub import hf_hub_download

        for plan in unique.values():
            target = videos / plan["source"]
            if not target.exists():
                hf_hub_download(
                    repo_id=inv["dataset"],
                    repo_type="dataset",
                    revision=inv["version"],
                    filename=plan["source"],
                    local_dir=videos,
                )
            if not target.is_file() or target.stat().st_size == 0:
                raise ValueError("Missing video " + plan["source"])
        print("Present", len(unique), "selected MP4 files")
        return
    if args.check_media:
        traces = [prepare_media(videos, plan)[1] for plan in unique.values()]
        write_json(args.output / "checks" / f"media-{args.shard}.json", traces)
        print(
            "Decoded",
            len(traces),
            "sources",
            sum(len(t["frame_idx"]) for t in traces),
            "frames",
            sum(t["samples"] for t in traces),
            "samples",
        )
        return
    os.environ["ANONYMIZED_TELEMETRY"] = "FALSE"
    model = None
    with upstream(args.egolife / "EgoRAG") as (module, _, _):
        for i, (q, row) in enumerate(jobs):
            key = part_key(q, row, args.mode, model_id, meta["index"]["fingerprint"])
            part = args.output / "parts" / (key + ".json")
            if part.exists():
                existing = json.loads(part.read_bytes())
                verify_reads(row["evidence"], existing["video_reads"], args.mode)
                if all(
                    t["source_hash"] == file_hash(videos / table[t["id"]][0]["source"])
                    for t in existing["video_reads"]
                ):
                    continue
            if model is None:
                model = load_model(
                    args.egolife.resolve(),
                    args.checkpoint,
                    args.whisper_path,
                    port=args.port_base + args.shard,
                )
                from egogpt.conversation import conv_templates

                answer = LocalAnswer(model, conv_templates["qwen_1_5"])
            result = answer_video(
                module,
                q,
                row,
                table,
                lambda plan, prompt, engine=model: prepare_media(
                    videos, plan, engine, prompt
                ),
                answer,
                model_id,
                args.mode,
            )
            verify_reads(row["evidence"], result["video_reads"], args.mode)
            write_json(part, dict(result, key=key))
            print(i + 1, q.id, "cards", len(result["card_ids"]), flush=True)


if __name__ == "__main__":
    main()
