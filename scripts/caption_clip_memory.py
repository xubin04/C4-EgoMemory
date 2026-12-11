from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from egomemory.srt_memory import load_egolife_cues
from egomemory.video_reader import VideoTimeline
from egomemory.vlm_client import VisionLanguageClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Caption native clips with Qwen3-VL.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "vedio_test_20")
    parser.add_argument("--manifest", type=Path, default=ROOT / "results/egorag/clip_manifest.jsonl")
    parser.add_argument("--structured-memory", type=Path, default=ROOT / "results/memory_pilot/memory_linked.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/egorag/memory_qwen")
    parser.add_argument("--provider", default="siliconflow")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_clip_manifest(args.manifest)
    if args.limit is not None:
        manifest = manifest[: args.limit]
    cues = load_egolife_cues(args.data_root)
    timeline = VideoTimeline(args.data_root / "A1_JAKE/DAY1")
    client = VisionLanguageClient(
        provider=args.provider, model=args.model, max_tokens=2200, image_max_side=768
    )
    builder = EgoGPTStyleClipCaptionBuilder(timeline, cues, client, args.output_dir / "cache")
    started = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = {executor.submit(builder.build, clip): clip for clip in manifest}
        for completed, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            results.append(result)
            print(
                f"[{completed}/{len(futures)}] {result['clip_id']} "
                f"{result['status']} cache={result['cache_hit']}",
                flush=True,
            )
    base_clips = build_clip_memory_records(
        manifest, cues, load_structured_records(args.structured_memory)
    )
    clips = overlay_qwen_captions(base_clips, results)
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
    }
    (args.output_dir / "caption_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

