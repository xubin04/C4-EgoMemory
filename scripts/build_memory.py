"""Unified memory building CLI: manifest, caption, hierarchy, and EgoLife preparation."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.datasets import caption as egolife_caption, load_clips, load_groundvqa_split, prepare as prepare_egolife_split
from egomemory.egolife import summarize_diary, upstream, validate as validate_diary, write_json
from egomemory.memory import (
    EgoGPTStyleClipCaptionBuilder,
    HierarchicalMemoryBank,
    QwenHierarchySummarizer,
    build_clip_memory_records,
    build_extractively_summarized_hierarchy,
    load_egolife_cues,
    load_structured_records,
    overlay_qwen_captions,
    parse_relative_srt,
    qwen_summarize_hierarchy,
    write_memory_bank,
)
from egomemory.video import (
    VideoTimeline,
    build_clip_manifest,
    load_clip_manifest,
    write_clip_manifest,
)
from egomemory.vlm import VisionLanguageClient


def cmd_manifest(args: argparse.Namespace) -> None:
    entries = []
    if args.qa_json is not None:
        videos = load_groundvqa_split(args.qa_json, split=args.split)
        for video in videos:
            tl = VideoTimeline.from_video(video.video_path)
            entries.extend(build_clip_manifest(tl, video.video_id, args.date, representative_frame_count=args.representative_frames))
    else:
        tl = VideoTimeline(args.video_root)
        entries = build_clip_manifest(tl, args.video_id, args.date, representative_frame_count=args.representative_frames)
    write_clip_manifest(args.output, entries)
    print(json.dumps({"output": str(args.output), "clips": len(entries)}, indent=2))


def cmd_caption(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_clip_manifest(args.manifest)[: args.limit]
    client = VisionLanguageClient(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        max_tokens=3000,
        image_max_side=args.image_max_side,
    )

    timelines: dict[str, VideoTimeline] = {}
    cues_by_video: dict[str, list] = {}
    if args.qa_json is not None:
        videos = load_groundvqa_split(args.qa_json)
        for video in videos:
            timelines[video.video_id] = VideoTimeline.from_video(video.video_path)
            srt = (args.transcript_dir / f"{video.video_path.stem}.srt") if args.transcript_dir else None
            cues_by_video[video.video_id] = parse_relative_srt(srt) if (srt and srt.exists()) else []
        all_cues = [c for cues in cues_by_video.values() for c in cues]
    else:
        cues = load_egolife_cues(args.data_root)
        all_cues = cues
        default_tl = VideoTimeline(args.data_root)
        for clip in manifest:
            timelines.setdefault(clip.video_id, default_tl)
            cues_by_video.setdefault(clip.video_id, cues)

    builders = {
        vid: EgoGPTStyleClipCaptionBuilder(tl, cues_by_video.get(vid, []), client, args.output_dir / "cache")
        for vid, tl in timelines.items()
    }
    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(builders[clip.video_id].build, clip): clip for clip in manifest}
        for done, future in enumerate(as_completed(futures), 1):
            res = future.result()
            results.append(res)
            print(f"[{done}/{len(futures)}] {res['clip_id']} {res['status']}", flush=True)

    base = build_clip_memory_records(manifest, all_cues, load_structured_records(args.structured_memory))
    clips = overlay_qwen_captions(base, results)
    hours, days = build_extractively_summarized_hierarchy(clips)
    write_memory_bank(args.output_dir, clips, hours, days)
    metrics = {
        "clips": len(clips),
        "clips_ok": sum(1 for r in results if r.get("status") == "ok"),
        "clips_error": sum(1 for r in results if r.get("status") != "ok"),
        "caption_input_tokens": sum(int(r.get("input_tokens", 0) or 0) for r in results),
        "caption_output_tokens": sum(int(r.get("output_tokens", 0) or 0) for r in results),
        "image_max_side": args.image_max_side,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (args.output_dir / "caption_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def cmd_hierarchy(args: argparse.Namespace) -> None:
    if args.manifest is not None:
        manifest = load_clip_manifest(args.manifest)
        cues = load_egolife_cues(args.data_root) if args.data_root else []
        clips = build_clip_memory_records(manifest, cues, load_structured_records(args.structured_memory))
        hours, days = build_extractively_summarized_hierarchy(clips)
        write_memory_bank(args.output_dir, clips, hours, days)
        print(json.dumps({"clips": len(clips), "hours": len(hours), "days": len(days), "mode": "extractive"}, indent=2))
        return

    started = time.perf_counter()
    memory = HierarchicalMemoryBank.from_directory(args.memory_dir)
    client = VisionLanguageClient(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        max_tokens=2000,
    )
    summarizer = QwenHierarchySummarizer(client, args.memory_dir / "summary_cache")
    hours, days, results = qwen_summarize_hierarchy(memory.clips, memory.hour_summaries, memory.day_summaries, summarizer)
    write_memory_bank(args.memory_dir, memory.clips, hours, days)
    metrics = {
        "hours": len(hours),
        "days": len(days),
        "calls": len(results),
        "summary_input_tokens": sum(int(r.get("input_tokens", 0) or 0) for r in results),
        "summary_output_tokens": sum(int(r.get("output_tokens", 0) or 0) for r in results),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "mode": "qwen",
    }
    (args.memory_dir / "hierarchy_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def cmd_egolife_prepare(args: argparse.Namespace) -> None:
    info = prepare_egolife_split(args.root)
    print("Prepared EgoLife bank:", info)
    if args.build_diary:
        clips = load_clips(args.root)[: args.limit]
        docs = [egolife_caption(c) for c in clips]
        with upstream(args.egorag_root) as (_, events, _):
            diary = summarize_diary(clips, docs, events)
        validate_diary(diary, clips, docs)
        write_json(args.root / "diary.json", diary)
        print("Wrote diary.json with", len(diary["hours"]), "hours")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("manifest", help="Build 30s source-boundary-preserving clip manifest")
    p_manifest.add_argument("--qa-json", type=Path)
    p_manifest.add_argument("--split")
    p_manifest.add_argument("--video-root", type=Path, default=ROOT / "vedio_test_20/A1_JAKE/DAY1")
    p_manifest.add_argument("--video-id", default="A1_JAKE_DAY1")
    p_manifest.add_argument("--date", default="DAY1")
    p_manifest.add_argument("--output", type=Path, required=True)
    p_manifest.add_argument("--representative-frames", type=int, default=30)
    p_manifest.set_defaults(func=cmd_manifest)

    p_cap = sub.add_parser("caption", help="Caption clip manifest with VLM and write memory bank")
    p_cap.add_argument("--qa-json", type=Path)
    p_cap.add_argument("--data-root", type=Path, default=ROOT / "vedio_test_20")
    p_cap.add_argument("--manifest", type=Path, required=True)
    p_cap.add_argument("--transcript-dir", type=Path)
    p_cap.add_argument("--structured-memory", type=Path)
    p_cap.add_argument("--output-dir", type=Path, required=True)
    p_cap.add_argument("--provider", default="siliconflow")
    p_cap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p_cap.add_argument("--base-url")
    p_cap.add_argument("--image-max-side", type=int, default=768)
    p_cap.add_argument("--workers", type=int, default=3)
    p_cap.add_argument("--limit", type=int)
    p_cap.set_defaults(func=cmd_caption)

    p_hier = sub.add_parser("hierarchy", help="Build extractive or Qwen hour/day summaries")
    p_hier.add_argument("--manifest", type=Path)
    p_hier.add_argument("--data-root", type=Path)
    p_hier.add_argument("--structured-memory", type=Path)
    p_hier.add_argument("--output-dir", type=Path, default=ROOT / "results/egorag/memory")
    p_hier.add_argument("--memory-dir", type=Path, default=ROOT / "results/egorag/memory_qwen")
    p_hier.add_argument("--provider", default="siliconflow")
    p_hier.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    p_hier.add_argument("--base-url")
    p_hier.set_defaults(func=cmd_hierarchy)

    p_ego = sub.add_parser("egolife-prepare", help="Prepare EgoLife Jake public split and optional diary")
    p_ego.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake")
    p_ego.add_argument("--egorag-root", type=Path, default=ROOT.parent / "EgoLife/EgoRAG")
    p_ego.add_argument("--build-diary", action="store_true")
    p_ego.add_argument("--limit", type=int)
    p_ego.set_defaults(func=cmd_egolife_prepare)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
