"""No API calls. Re-evaluate cached choices, and score planned/decoded frame coverage separately."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from evaluate_focus import (MODES, VideoTimeline, fits_three_clips, load_groundvqa_split,
                            iter_samples, select, write_csv)


def decode_clock(timeline, points, cutoff):
    """Check presentation timestamps from the actual dev source; no frame files saved."""
    import cv2
    actual = {}
    for clip in timeline.clips:
        capture = cv2.VideoCapture(str(clip.path))
        try:
            for t in sorted(set(points)):
                source, offset = timeline.locate(t)
                if source != clip:
                    continue
                capture.set(cv2.CAP_PROP_POS_MSEC, offset * 1000)
                ok, image = capture.read()
                stamp = clip.start + capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if (not ok or image is None or not clip.start <= stamp <= cutoff + 1e-6
                        or abs(stamp - t) > 1 / clip.fps + 1e-6):
                    raise ValueError("Missing frame, unexpected PTS or future evidence")
                actual[t] = stamp
        finally:
            capture.release()
    return actual


def replay(q, route, decode):
    tl = VideoTimeline.from_video(q.video_path)
    plans = {m: select(q, tl, m, route).point_timestamps for m in MODES}
    points = {t for row in plans.values() for t in row}
    if any(not tl.start <= t <= q.query_time for t in points):
        raise ValueError("Future sample")
    clock = decode_clock(tl, points, q.query_time) if decode else {t: t for t in points}
    plans = {m: sorted({clock[t] for t in row}) for m, row in plans.items()}
    return plans, fits_three_clips(tl, q.query_time)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dev", type=Path)
    parser.add_argument("--fixtures", type=Path, default=Path("results/ac_focus"))
    parser.add_argument("--out", type=Path, default=Path(".official-cache/focus/replay"))
    parser.add_argument("--decode", action="store_true")
    args = parser.parse_args()
    samples = list(iter_samples(load_groundvqa_split(args.dev, split="dev")))
    routes = json.loads((args.fixtures / "routes.json").read_text(encoding="utf8"))
    with (args.fixtures / "choices.csv").open(encoding="utf8") as f:
        choices = {(int(x["index"]), x["method"]): x for x in csv.DictReader(f)}
    data = []
    for n, (s, route) in enumerate(zip(samples, routes, strict=True), 1):
        plans, short = replay(s.public, route, args.decode)
        data.append((n, plans, short))
        print(n, "validated", flush=True)
    rows, answers, summary = [], [], []
    for n, plans, short in data:
        truth = samples[n - 1].ground_truth
        windows = truth.temporal_windows
        for mode, pts in plans.items():
            count = sum(any(a <= t <= b for a, b in windows) for t in pts)
            rows.append(dict(index=n, method=mode, frames=len(pts), inside=count,
                             hit=int(count > 0), at_least_two=int(count >= 2),
                             clock="decoded" if args.decode else "planned"))
        # Branch choice depends only on history length. Text and visual prompts differ.
        for mode, source in [("M0", "M0"), ("M1", "M1"), ("M2-text", "rerank_qw_full"),
                             ("M2-Budget", "M1" if short else "rerank_qw_full"),
                             ("M2-grounded", "grounded"),
                             ("M2-short-grounded", "M1" if short else "grounded")]:
            x = choices[n, source]
            answers.append(dict(index=n, method=mode, source=source,
                                correct=int(x["prediction"] == truth.answer_letter),
                                tokens=int(x["tokens"])))
    for m in MODES:
        group = [r for r in rows if r["method"] == m]
        summary.append(dict(method=m, n=len(group), hit=sum(r["hit"] for r in group),
                            at_least_two=sum(r["at_least_two"] for r in group),
                            frames=sum(r["frames"] for r in group),
                            clock=group[0]["clock"]))
    scores = []
    for m in dict.fromkeys(x["method"] for x in answers):
        group = [x for x in answers if x["method"] == m]
        scores.append(dict(method=m, n=len(group), correct=sum(x["correct"] for x in group),
                           avg_query_tokens=round(mean(x["tokens"] for x in group), 1)))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, items in [("coverage", summary), ("frame_counts", rows),
                        ("cached_scores", scores), ("cached_pairs", answers)]:
        write_csv(args.out / (name + ".csv"), items)
    print(summary, scores)


if __name__ == "__main__":
    main()
