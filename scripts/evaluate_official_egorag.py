"""Run official retrieval and SiliconFlow QA on the GroundVQA development split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from egomemory.memory_bank import HierarchicalMemoryBank, ClipMemory
from egomemory.official_egorag import (
    QWEN, DEEPSEEK, REVISION, SiliconFlow, upstream, source_rows, load_encoder, build_index,
    make_diary, retrieve, answer, write_json, visual_answer, frame_index,
)
from egomemory.qaego4d import load_groundvqa_split, iter_samples, evidence_window_hit
from egomemory.strategies import EvidenceSelection


def score(row, truth):
    spans = [(e["start"], e["end"]) for e in row["evidence"]]
    selection = EvidenceSelection("M2-Official", interval_timestamps=spans)
    return dict(**row, gold=truth.answer_letter,
                correct=row["predicted"] == truth.answer_letter if row["predicted"] else None,
                temporal_valid=all(0 <= a < b <= row["query_time"] for a, b in spans),
                target_hit=evidence_window_hit(selection, truth.temporal_windows, tolerance=0.5),
                target_windows=truth.temporal_windows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--egorag-root", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    base = ROOT / "results/groundvqa/dev"
    p.add_argument("--memory", type=Path, default=base / "paper_method_v3/memory")
    p.add_argument("--output", type=Path, default=ROOT / ".official-cache/run")
    p.add_argument("--cache", type=Path, default=ROOT / ".official-cache")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--models", nargs="+", default=[QWEN, DEEPSEEK])
    p.add_argument("--router", default=QWEN)
    p.add_argument("--units", nargs="+", choices=["sentence", "clip", "question", "expanded", "multi",
                                                 "image", "fusion", "rerank"],
                   default=["sentence", "clip"])
    p.add_argument("--modes", nargs="+", choices=["cards", "full", "bypass", "visual", "prior", "rotate"],
                   default=["cards"])
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--visual-cache", type=Path)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("Expected a positive worker count")
    if "rotate" in args.modes and "visual" in args.modes:
        p.error("Run visual and permutation controls separately")
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    if not args.offline and not os.environ.get("SILICONFLOW_API_KEY"):
        p.error("Set SILICONFLOW_API_KEY locally")
    samples = list(iter_samples(load_groundvqa_split(args.dev, split="dev")))
    if len(samples) != 20 or len({s.public.question_id for s in samples}) != 20:
        p.error("Expected exactly 20 distinct development questions")
    questions = [s.public for s in samples]
    api = SiliconFlow(args.cache / "api", args.offline)
    if args.memory.is_file():
        clips = [ClipMemory.from_dict(json.loads(line))
                 for line in args.memory.read_text(encoding="utf8").splitlines()]
        bank = HierarchicalMemoryBank(clips, [], [])
    else:
        bank = HierarchicalMemoryBank.from_directory(args.memory)
    if "visual" in args.modes and not args.retrieval_only:
        if args.models != [QWEN] or args.modes != ["visual"] or args.offline:
            p.error("Visual evaluation requires online --models Qwen/Qwen3-VL-8B-Instruct --modes visual")
        from egomemory.qa_answerer import QwenACAnswerer
        answerer = QwenACAnswerer(args.visual_cache or args.cache / "visual", provider="siliconflow")
    contexts, ingest, results = {}, [], []
    started = time.perf_counter()
    with upstream(args.egorag_root) as modules, ThreadPoolExecutor(args.workers) as pool:
        encoder = load_encoder(modules[2], args.device)
        print("OpenCLIP loaded", flush=True)
        for q in questions:
            key = q.video_id, q.query_time
            if key in contexts:
                continue
            rows, lookup = source_rows(bank, q)
            diary = pool.submit(make_diary, modules[1], lookup, api, args.router)
            start = time.perf_counter()
            agent = build_index(modules, encoder, q, rows, args.cache / "db")
            if {"image", "fusion"}.intersection(args.units):
                agent.database_t.frame_vectors = frame_index(encoder, q, lookup, args.cache / "frames")
            contexts[key] = agent, lookup, diary
            ingest.append(dict(video_id=q.video_id, cutoff=q.query_time, clips=len(rows),
                               sentences=agent.database_t.collection.count(),
                               index_wall_ms=round((time.perf_counter()-start)*1000)))
        for info, (_, _, future) in zip(ingest, contexts.values()):
            info["calls"] = future.result()["calls"]
        print("Indexed", [(i["clips"], i["sentences"]) for i in ingest], flush=True)

        def search(q, unit):
            agent, lookup, diary = contexts[q.video_id, q.query_time]
            return agent, retrieve(modules[0], agent, diary.result(), q, lookup, api, args.router, unit)

        for unit in args.units:
            retrieved = list(pool.map(lambda q: search(q, unit), questions))
            if "rotate" in args.modes:
                for q, (_, query) in zip(questions, retrieved):
                    choices = q.choices[1:] + q.choices[:1]
                    query["rotated_options"] = "\n".join(f"{k}. {v}" for k, v in zip("ABCD", choices))
            print(unit, "retrieved", len(retrieved), "fallbacks",
                  sum(bool(q["fallback"]) for _, q in retrieved), flush=True)
            if args.retrieval_only:
                for _, query in retrieved:
                    results.append(dict(**{k: v for k, v in query.items() if k not in ("ranges", "options")},
                                        predicted=None, mode="retrieval", model="none",
                                        route=query["ranges"][0]["query_range"]))
                continue
            if args.modes == ["visual"]:
                jobs = [pool.submit(visual_answer, q, query, bank, answerer)
                        for q, (_, query) in zip(questions, retrieved)]
            else:
                jobs = [pool.submit(answer, agent, query, api, model, mode)
                        for agent, query in retrieved for mode in args.modes for model in args.models]
            for i, job in enumerate(as_completed(jobs), 1):
                results.append(job.result())
                if i % 10 == 0:
                    print(unit, i, "/", len(jobs), flush=True)
    # Only the scorer below can read annotations. No labels are passed to the agent.
    truth = {s.public.question_id: s.ground_truth for s in samples}
    rows = [score(r, truth[r["question_id"]]) for r in results]
    rows.sort(key=lambda r: (r["unit"], r["mode"], r["model"], r["question_id"]))
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "run.json", dict(revision=REVISION, device=args.device, router=args.router,
               caption_sources=sorted(set(c.caption_source for c in bank.clips)),
               dev_hash=hashlib.sha256(args.dev.read_bytes()).hexdigest(),
               memory_hash=hashlib.sha256(
                   (args.memory if args.memory.is_file() else args.memory / "clip_memory.jsonl").read_bytes()).hexdigest(),
               workers=args.workers, elapsed_s=round(time.perf_counter()-started, 2), ingest=ingest))
    with (args.output / "predictions.jsonl").open("w", encoding="utf8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)
    if args.retrieval_only:
        for unit in args.units:
            print(unit, "hits", sum(r["target_hit"] for r in rows if r["unit"] == unit))
        return
    for unit in args.units:
        for mode in args.modes:
            for model in args.models:
                part = [r for r in rows if (r["unit"], r["mode"], r["model"]) == (unit, mode, model)]
                print(unit, mode, model, sum(r["correct"] for r in part),
                      "hits", sum(r["target_hit"] for r in part), "/", len(part))


if __name__ == "__main__":
    main()
