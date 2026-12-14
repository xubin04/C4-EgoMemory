"""Run blind inference from the public inventory. No evaluation file is opened here."""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from egomemory.jake_events import POLICIES, TERMS, VERSION, Terms
from egomemory.jake_retrieval import CuePool, answer_one, load_index, retrieve_one
from egomemory.official_egorag import (
    DEEPSEEK,
    QWEN,
    REVISION,
    SiliconFlow,
    load_encoder,
    upstream,
    write_json,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / ".official-cache/jake")
    p.add_argument("--egorag-root", type=Path, default=ROOT.parent / "EgoLife/EgoRAG")
    p.add_argument(
        "--policy",
        choices=[
            "flat",
            "hierarchy",
            "agent",
            "prior",
            "native",
            "paper3",
            "cue",
            "mix",
            *POLICIES,
        ],
        default="agent",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--diary", action="store_true", help="Use precomputed upstream-style diary.json"
    )
    p.add_argument("--model", choices=[QWEN, DEEPSEEK], default=QWEN)
    p.add_argument("--kind", choices=["both", "audio", "visual"], default="both")
    p.add_argument("--rotate", type=int, choices=range(4), default=0)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument(
        "--min-interval",
        type=float,
        default=0.48,
        help="Minimum seconds between new SiliconFlow requests per process",
    )
    p.add_argument("--offline", action="store_true")
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if (
        args.workers < 1
        or args.min_interval < 0
        or (args.limit is not None and args.limit < 1)
    ):
        p.error("Use positive workers and limit and a non-negative interval")
    if not args.offline and not os.environ.get("SILICONFLOW_API_KEY"):
        p.error("Set SILICONFLOW_API_KEY in the local environment or use --offline")
    os.environ["ANONYMIZED_TELEMETRY"] = "FALSE"
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
    started = time.perf_counter()
    bank = load_index(args.root, args.kind)
    clips, questions, docs = bank[:3]
    diary = None
    if args.diary:
        from egomemory.jake_diary import validate

        if args.policy not in ("agent", "native", "paper3"):
            p.error("Diary routing is supported by agent, native or paper3")
        diary = json.loads((args.root / "diary.json").read_bytes())
        validate(diary, clips, docs)
    pool_cues = None
    terms = None
    if args.policy in ("cue", "mix", *POLICIES):
        if (
            args.kind != "both"
            or json.loads((args.root / "index_both.json").read_bytes())["encoder"]
            == "openclip"
        ):
            p.error("Cue retrieval requires --kind both and the BGE index")
        pool_cues = CuePool(args.root, clips)
        if args.policy in TERMS:
            terms = Terms(docs)
    table = {c["id"]: (c, text) for c, text in zip(clips, docs)}
    questions = questions[: args.limit]
    api = SiliconFlow(args.root / "api", args.offline, min_interval=args.min_interval)
    print(f"{args.policy} / {len(questions)} queries / {len(table)} clips", flush=True)
    with upstream(args.egorag_root) as (module, _, chroma):
        encoder = None
        if args.policy in ("native", "paper3"):
            if (
                json.loads((args.root / f"index_{args.kind}.json").read_bytes())[
                    "encoder"
                ]
                != "openclip"
            ):
                p.error("Native retrieval requires --encoder openclip at indexing")
            encoder = load_encoder(chroma, args.device)

        def run(i):
            q = questions[i]
            if args.policy == "prior":
                row = {
                    "id": q.id,
                    "day": q.day,
                    "time": q.time,
                    "policy": "prior",
                    "fallback": False,
                    "days": [],
                    "hours": [],
                    "evidence": [],
                    "route_calls": [],
                    "retrieval_ms": 0,
                }
            else:
                row = retrieve_one(
                    module,
                    bank,
                    i,
                    args.policy,
                    api,
                    QWEN,
                    encoder,
                    pool_cues,
                    diary,
                    terms,
                )
            if not args.retrieval_only:
                row = answer_one(module, q, row, table, api, args.model, args.rotate)
            return row

        rows = {}
        errors = []
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = {pool.submit(run, i): i for i in range(len(questions))}
            for n, job in enumerate(as_completed(jobs), 1):
                i = jobs[job]
                try:
                    rows[i] = job.result()
                except (RuntimeError, ValueError, OSError) as exc:
                    reason = (
                        str(exc)[:150]
                        if isinstance(exc, (ValueError, RuntimeError))
                        else type(exc).__name__
                    )
                    print("Failed", questions[i].id, reason, flush=True)
                    errors.append(questions[i].id)
                    if len(errors) >= 8:
                        for pending in jobs:
                            pending.cancel()
                        break
                if n % 50 == 0 or n == 1:
                    print(
                        n,
                        "elapsed",
                        round(time.perf_counter() - started, 1),
                        flush=True,
                    )
    if errors:
        raise RuntimeError(
            f"{len(errors)} failures. Rerun with cache. No partial score published."
        )
    args.output.mkdir(exist_ok=True, parents=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf8") as stream:
        for i in range(len(questions)):
            print(json.dumps(rows[i]), file=stream)
    write_json(
        args.output / "run.json",
        {
            "upstream": REVISION,
            "policy": args.policy,
            **({"extension": VERSION} if args.policy in POLICIES else {}),
            "kind": args.kind,
            "captions": "EgoGPT"
            if (args.root / "caption_config.json").exists()
            else "EgoLifeCap",
            "interval": args.min_interval,
            "diary": args.diary,
            "cue_index": json.loads((args.root / "cues.json").read_bytes())
            if pool_cues
            else None,
            "model": args.model if not args.retrieval_only else None,
            "rotation": args.rotate,
            "count": len(rows),
            "workers": args.workers,
            "elapsed_s": round(time.perf_counter() - started, 2),
            "index": json.loads((args.root / f"index_{args.kind}.json").read_bytes()),
        },
    )
    print("Saved", len(rows), "predictions", flush=True)


if __name__ == "__main__":
    main()
