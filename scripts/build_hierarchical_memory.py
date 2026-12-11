from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.clip_index import load_clip_manifest
from egomemory.memory_bank_builder import (
    build_clip_memory_records,
    build_extractively_summarized_hierarchy,
    load_structured_records,
    write_memory_bank,
)
from egomemory.srt_memory import load_egolife_cues


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adapt B observations and original transcripts to EgoRAG JSONL."
    )
    parser.add_argument("--data-root", type=Path, default=ROOT / "vedio_test_20")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "results/egorag/clip_manifest.jsonl"
    )
    parser.add_argument(
        "--structured-memory",
        type=Path,
        default=ROOT / "results/memory_pilot/memory_linked.jsonl",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/egorag/memory")
    args = parser.parse_args()

    manifest = load_clip_manifest(args.manifest)
    cues = load_egolife_cues(args.data_root)
    structured = load_structured_records(args.structured_memory)
    clips = build_clip_memory_records(manifest, cues, structured)
    hours, days = build_extractively_summarized_hierarchy(clips)
    write_memory_bank(args.output_dir, clips, hours, days)
    proxy_clips = sum(item.caption_source == "dataset_action_narration_proxy" for item in clips)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "clips": len(clips),
                "hour_summaries": len(hours),
                "day_summaries": len(days),
                "clips_with_qwen_structured_observations": len(clips) - proxy_clips,
                "clips_using_dataset_proxy": proxy_clips,
                "summary_method": "extractive_bootstrap",
                "warning": (
                    "Bootstrap files exercise A+C only. Replace proxy captions and summaries "
                    "with B's Qwen3-VL clip_memory/hour/day JSONL for the final model run."
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

