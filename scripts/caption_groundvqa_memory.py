from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.clip_caption_builder import EgoGPTStyleClipCaptionBuilder, overlay_qwen_captions
from egomemory.clip_index import load_clip_manifest
from egomemory.memory_bank_builder import (
    build_clip_memory_records,
    build_extractively_summarized_hierarchy,
    load_structured_records,
    write_memory_bank,
)
from egomemory.memory_bank import HierarchicalMemoryBank
from egomemory.qaego4d import load_groundvqa_split
from egomemory.srt_memory import parse_relative_srt
from egomemory.video_reader import VideoTimeline
from egomemory.vlm_client import VisionLanguageClient


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build EgoGPT-style GroundVQA clip memory with Qwen3-VL."
    )
    parser.add_argument("--qa-json", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--structured-memory", type=Path)
    parser.add_argument("--fallback-memory-dir", type=Path)
    parser.add_argument(
        "--transcript-dir",
        type=Path,
        help="Optional relative-time SRT directory; filenames must match video stems.",
    )
    parser.add_argument("--provider", default="siliconflow")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-retry-errors", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_clip_manifest(args.manifest)
    if args.limit is not None:
        manifest = manifest[: args.limit]
    videos = load_groundvqa_split(args.qa_json)
    timelines = {
        video.video_id: VideoTimeline.from_video(video.video_path) for video in videos
    }
    cues_by_video = {}
    for video in videos:
        transcript_path = (
            args.transcript_dir / f"{video.video_path.stem}.srt"
            if args.transcript_dir is not None
            else None
        )
        cues_by_video[video.video_id] = (
            parse_relative_srt(transcript_path)
            if transcript_path is not None and transcript_path.exists()
            else []
        )
    client = VisionLanguageClient(
        provider=args.provider, model=args.model, max_tokens=3500, image_max_side=768
    )
    builders = {
        video_id: EgoGPTStyleClipCaptionBuilder(
            timeline, cues_by_video[video_id], client, args.output_dir / "cache"
        )
        for video_id, timeline in timelines.items()
    }
    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {
            executor.submit(
                builders[clip.video_id].build, clip, not args.no_retry_errors
            ): clip
            for clip in manifest
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            print(
                f"[{completed}/{len(futures)}] {result['clip_id']} "
                f"{result['status']} cache={result['cache_hit']}",
                flush=True,
            )

    base = build_clip_memory_records(
        manifest,
        [],
        load_structured_records(args.structured_memory),
        cues_by_video=cues_by_video,
    )
    clips = overlay_qwen_captions(base, results)
    fallback_count = 0
    if args.fallback_memory_dir is not None:
        fallback_bank = HierarchicalMemoryBank.from_directory(args.fallback_memory_dir)
        fallback_by_id = fallback_bank.clips_by_id
        repaired = []
        for clip in clips:
            fallback = fallback_by_id.get(clip.clip_id)
            if clip.visual_caption.strip() or fallback is None or not fallback.visual_caption.strip():
                repaired.append(clip)
                continue
            ingestion = dict(clip.ingestion)
            ingestion["caption_fallback_from"] = str(args.fallback_memory_dir.resolve())
            repaired.append(
                replace(
                    clip,
                    visual_caption=fallback.visual_caption,
                    caption_source=f"{fallback.caption_source}_fallback",
                    ingestion=ingestion,
                )
            )
            fallback_count += 1
        clips = repaired
    hours, days = build_extractively_summarized_hierarchy(clips)
    write_memory_bank(args.output_dir, clips, hours, days)
    ok = [item for item in results if item["status"] == "ok"]
    metrics = {
        "clips_requested": len(results),
        "clips_ok": len(ok),
        "clips_error": len(results) - len(ok),
        "cache_hits": sum(bool(item["cache_hit"]) for item in results),
        "provider": args.provider,
        "model": args.model,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "input_tokens": sum(item.get("input_tokens") or 0 for item in ok),
        "output_tokens": sum(item.get("output_tokens") or 0 for item in ok),
        "videos": len({clip.video_id for clip in manifest}),
        "transcript_source": (
            "relative_srt" if any(cues_by_video.values()) else "none_in_groundvqa_release"
        ),
        "transcript_files": sum(bool(cues) for cues in cues_by_video.values()),
        "fallback_captions": fallback_count,
        "effective_captioned_clips": sum(bool(clip.visual_caption.strip()) for clip in clips),
    }
    (args.output_dir / "caption_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
