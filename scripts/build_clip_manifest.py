from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.clip_index import build_clip_manifest, write_clip_manifest
from egomemory.video_reader import VideoTimeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Build native 30-second EgoLife clips.")
    parser.add_argument("--video-root", type=Path, default=ROOT / "vedio_test_20/A1_JAKE/DAY1")
    parser.add_argument("--video-id", default="A1_JAKE_DAY1")
    parser.add_argument("--date", default="DAY1")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/egorag/clip_manifest.jsonl"
    )
    parser.add_argument("--representative-frames", type=int, default=3)
    args = parser.parse_args()

    timeline = VideoTimeline(args.video_root)
    entries = build_clip_manifest(
        timeline,
        args.video_id,
        args.date,
        representative_frame_count=args.representative_frames,
    )
    write_clip_manifest(args.output, entries)
    gaps = []
    for previous, current in zip(entries, entries[1:]):
        gap = current.start_time - previous.end_time
        if gap > 1e-3:
            gaps.append(gap)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "clips": len(entries),
                "source_videos": len(timeline.clips),
                "start_time": entries[0].start_time,
                "end_time": entries[-1].end_time,
                "gaps": len(gaps),
                "gap_seconds": round(sum(gaps), 3),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

