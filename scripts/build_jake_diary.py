"""Summarize a caption bank without opening any QA annotation."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from egomemory.egolifeqa import caption, load_clips
from egomemory.jake_diary import summarize, validate
from egomemory.official_egorag import DEEPSEEK, QWEN, SiliconFlow, upstream, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake-model")
    p.add_argument("--egorag-root", type=Path, default=ROOT.parent / "EgoLife/EgoRAG")
    p.add_argument("--model", choices=[QWEN, DEEPSEEK], default=QWEN)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--min-interval", type=float, default=3.5)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if (
        args.workers < 1
        or args.min_interval < 0
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("Use a positive limit and workers, and a non-negative interval")
    clips = load_clips(args.root)[: args.limit]
    docs = [caption(c) for c in clips]
    api = SiliconFlow(args.root / "api", args.offline, min_interval=args.min_interval)
    with upstream(args.egorag_root) as (_, events, _):
        result = summarize(clips, docs, events, api, args.model, args.workers)
    validate(result, clips, docs)
    write_json(
        args.root / ("diary-preview.json" if args.limit else "diary.json"), result
    )
    print(
        "Tokens",
        sum(
            c["tokens"]
            for l in ("minutes", "hours", "days")
            for r in result[l]
            for c in r["usage"]
        ),
    )


if __name__ == "__main__":
    main()
