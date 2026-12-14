"""Blind count controls on the public dev inputs, no annotated time windows."""
from pilot_visual_review import (Path, argparse, inputs, VideoTimeline, VisualReview,
                                 ThreadPoolExecutor, save)


def review_count(q, directory, policy):
    review = VisualReview(VideoTimeline.from_video(q.video_path), directory / "inspect")
    if policy == "localize":
        bounds, _ = review.locate_count(q)
    else:
        bounds = (max(0.0, q.query_time - 45), q.query_time)
    result = review.count_events(q, bounds)
    save(directory / ("review_" + policy) / (q.question_id + ".json"), result)
    print(q.question_id, policy, result["count"], result["needs_review"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("dev_root", type=Path)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(review_count, q, args.directory, policy)
                for kind,q,_ in inputs(args.archive,args.dev_root) if kind == "count"
                for policy in ("recent45", "localize")]
        for job in jobs:
            job.result()
