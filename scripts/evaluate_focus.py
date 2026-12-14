"""Paired C4 visual readout ablation. Accept only frozen public routes for this dev split."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomemory.ac_service import ACService
from egomemory.focus import fits_three_clips, visual_readout
from egomemory.qa_answerer import QwenACAnswerer
from egomemory.qaego4d import iter_samples, load_groundvqa_split
from egomemory.video_reader import VideoTimeline

MODES = ("M0", "M1", "M2-Frames", "M2-Focus", "M2-Dual")


def route_key(q):
    fields = [q.video_id, q.query_time, q.question, q.choices]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False).encode()).hexdigest()


def select(q, tl, mode, route):
    if mode in ("M0", "M1"):
        return ACService(q.video_id, tl).select_evidence(q.query_time, q.question, mode)
    if route["key"] != route_key(q):
        raise ValueError("Unexpected input for cached Top-3")
    return visual_readout(tl, q.query_time, q.question, route["spans"], focus=mode != "M2-Frames",
                          initial=route["initial"] if mode == "M2-Dual" else [])


def predict(q, mode, route, cache):
    tl = VideoTimeline.from_video(q.video_path)
    service = QwenACAnswerer(cache, provider="siliconflow", verify_evidence=False)
    start = time.perf_counter()
    sel = select(q, tl, mode, route)
    result = service.answer(q.answerer_item(), sel, tl)
    return dict(method=mode, strategy=sel.strategy, prediction=result.answer,
                points=sel.point_timestamps, answer_ms=result.latency_ms,
                tokens=result.input_tokens + result.output_tokens,
                route_tokens=route["retrieval_tokens"] if mode.startswith("M2")
                and not (mode in ("M2-Focus", "M2-Dual") and fits_three_clips(tl, q.query_time)) else 0,
                cached=result.cache_hit, run_ms=round(1000 * (time.perf_counter() - start)))


def predict_methods(q, route, cache):
    # Repeated frame sets must share one request/cache write, including the short M1 path.
    return {m: predict(q, m, route, cache) for m in MODES}


def score(public, truth, idx, result):
    row = dict(index=idx, **result)
    points = row.pop("points")
    if not points or any(not 0 <= t <= public.query_time for t in points):
        raise ValueError("Unsafe input frame")
    hit = any(a <= t <= b for t in points for a, b in truth.temporal_windows)
    correct = row["prediction"] == truth.answer_letter
    row.update(frames=len(points), valid=1, hit=int(hit), correct=int(correct),
               joint=int(hit and correct), total_tokens=row["tokens"] + row["route_tokens"])
    return row


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dev", type=Path)
    parser.add_argument("--routes", type=Path, default=Path("results/ac_focus/routes.json"))
    parser.add_argument("--cache", type=Path, default=Path(".official-cache/focus/answers"))
    parser.add_argument("--out", type=Path, default=Path(".official-cache/focus"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--run", action="store_true", help="Allow SiliconFlow inference")
    args = parser.parse_args()
    samples = list(iter_samples(load_groundvqa_split(args.dev, split="dev")))
    routes = json.loads(args.routes.read_text(encoding="utf8"))
    jobs = []
    for n, (s, route) in enumerate(zip(samples, routes, strict=True), 1):
        q = s.public
        tl = VideoTimeline.from_video(q.video_path)
        for mode in MODES:
            sel = select(q, tl, mode, route)
            if not sel.point_timestamps or max(sel.point_timestamps) > q.query_time:
                raise ValueError("Invalid evidence")
        jobs.append((n, q, route))
    if not args.run:
        print("Validated", len(jobs), "questions. No network calls.")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    # Catch invalid credentials before scheduling frame extraction or concurrent calls.
    import os
    import urllib.request
    import urllib.error
    token = os.environ.get("SILICONFLOW_API_KEY")
    if not token:
        raise SystemExit("Set SILICONFLOW_API_KEY locally")
    request = urllib.request.Request("https://api.siliconflow.cn/v1/models",
                                     headers={"Authorization": "Bearer " + token})
    try:
        with urllib.request.urlopen(request, timeout=15):
            pass
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"SiliconFlow preflight HTTP {exc.code}. No images sent.") from None
    predictions = {}
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(predict_methods, q, route, args.cache): n
                   for n, q, route in jobs}
        for f in as_completed(futures):
            key = futures[f]
            if f.exception():
                cause = f.exception().__cause__ or f.exception()
                print(key, type(cause).__name__, getattr(cause, "status_code", ""), flush=True)
                errors.append(key)
            else:
                for method, result in f.result().items():
                    predictions[key, method] = result
                print(key, "ok", flush=True)
    if errors:
        raise SystemExit(f"Incomplete runs {errors}. Retry with the same cache.")
    # Scoring can join annotations only after all inference is finished.
    rows = []
    traces = []
    for (n, m), result in sorted(predictions.items()):
        s = samples[n - 1]
        rows.append(score(s.public, s.ground_truth, n, result))
        traces.append(dict(index=n, **result))
    (args.out / "frames.json").write_text(json.dumps(traces), encoding="utf8")
    write_csv(args.out / "paired.csv", rows)
    summary = []
    for m in MODES:
        group = [r for r in rows if r["method"] == m]
        counts = {k: sum(r[k] for r in group) for k in ("correct", "hit", "joint", "valid")}
        means = {"avg_" + k: round(statistics.mean(r[k] for r in group), 2)
                 for k in ("frames", "tokens", "route_tokens", "total_tokens", "answer_ms")}
        summary.append(dict(method=m, n=len(group), **counts, **means))
        print(summary[-1])
    write_csv(args.out / "summary.csv", summary)


if __name__ == "__main__":
    main()
