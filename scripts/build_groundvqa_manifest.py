from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.clip_index import build_clip_manifest, write_clip_manifest
from egomemory.qaego4d import load_groundvqa_split
from egomemory.video_reader import VideoTimeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build source-boundary-preserving 30-second clips for GroundVQA/Ego4D."
    )
    parser.add_argument("--qa-json", type=Path, required=True)
    parser.add_argument("--split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--representative-frames",
        type=int,
        default=30,
        help="Frames per native 30-second clip; 30 approximates EgoLife's 1 FPS setting.",
    )
    args = parser.parse_args()

    videos = load_groundvqa_split(args.qa_json, split=args.split)
    entries = []
    metadata = []
    for video in videos:
        timeline = VideoTimeline.from_video(video.video_path)
        rows = build_clip_manifest(
            timeline,
            video.video_id,
            "DAY1",
            representative_frame_count=args.representative_frames,
        )
        entries.extend(rows)
        metadata.append(
            {
                "video_id": video.video_id,
                "video_path": str(video.video_path),
                "declared_duration": video.duration,
                "probed_duration": timeline.end,
                "clips": len(rows),
                "questions": len(video.samples),
            }
        )
    write_clip_manifest(args.output, entries)
    report = {
        "split": args.split or args.qa_json.parent.name,
        "qa_json": str(args.qa_json.resolve()),
        "videos": len(videos),
        "questions": sum(len(video.samples) for video in videos),
        "clips": len(entries),
        "representative_frames_per_clip": args.representative_frames,
        "video_seconds": sum(item["probed_duration"] for item in metadata),
        "duration_mismatches_over_0_2s": sum(
            abs(item["declared_duration"] - item["probed_duration"]) > 0.2
            for item in metadata
        ),
        "items": metadata,
    }
    metrics_path = args.output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({**report, "items": "see metrics file"}, indent=2))


if __name__ == "__main__":
    main()
