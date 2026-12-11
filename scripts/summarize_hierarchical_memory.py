from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.hierarchy_summarizer import QwenHierarchySummarizer, qwen_summarize_hierarchy
from egomemory.memory_bank import HierarchicalMemoryBank
from egomemory.memory_bank_builder import write_memory_bank
from egomemory.vlm_client import VisionLanguageClient


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Qwen hourly and daily EgoRAG summaries.")
    parser.add_argument("--memory-dir", type=Path, default=ROOT / "results/egorag/memory_qwen")
    parser.add_argument("--provider", default="siliconflow")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    args = parser.parse_args()

    memory = HierarchicalMemoryBank.from_directory(args.memory_dir)
    client = VisionLanguageClient(provider=args.provider, model=args.model, max_tokens=2000)
    summarizer = QwenHierarchySummarizer(client, args.memory_dir / "summary_cache")
    hours, days, results = qwen_summarize_hierarchy(
        memory.clips, memory.hour_summaries, memory.day_summaries, summarizer
    )
    write_memory_bank(args.memory_dir, memory.clips, hours, days)
    metrics = {
        "hour_summaries": len(hours),
        "day_summaries": len(days),
        "summary_calls": len(results),
        "cache_hits": sum(bool(item["cache_hit"]) for item in results),
        "input_tokens": sum(item.get("input_tokens") or 0 for item in results),
        "output_tokens": sum(item.get("output_tokens") or 0 for item in results),
        "model": args.model,
    }
    (args.memory_dir / "summary_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

