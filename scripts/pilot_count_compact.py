"""Compact second opinion without answer choices for the recent-window diagnostic."""
from pilot_visual_review import Path, argparse, inputs, VideoTimeline, VisualReview, ThreadPoolExecutor, save
from egomemory.visual_review import match_count


def count_review(q, d):
    review = VisualReview(VideoTimeline.from_video(q.video_path), d/"inspect")
    lo = max(0, q.query_time - 45)
    times = [lo+(q.query_time-lo)*(i+.5)/64 for i in range(64)]
    result = review.inspect(q, """Estimate the requested count for the most recent relevant episode.
Track physical identities from frame to frame. Count each distinct sheet once even if both sides
are shown, or each distinct fastener touched by the driver once, even if there are repeated turns.
First identify key transitions such as a page change or changing tool contact position.
Do NOT enumerate every frame. Give one integer count plus a compact list of representative
frame indices (integers, one for each directly evidenced item). If some are hidden, note this.
Return only JSON {"estimate":number or null,"frames":[1,4],"confidence":"low/medium/high","reason":"short summary"}.
Frame indices are zero-based. The example indices illustrate format only.""", times, side=512, limit=400)
    x = result["result"]
    n = x.get("estimate")
    refs = x.get("frames") or []
    valid = (type(n) is int and n > 0 and all(type(i) is int and 0<=i<len(times) for i in refs)
             and n == len(refs) == len(set(refs)))
    result.update(option=match_count(n, q.choices) if type(n) is int and n>=0 else None,
                  consistent=valid)
    save(d/"compact"/(q.question_id+".json"),result)
    print(q.question_id, n, valid, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("archive","dev_root","directory"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(count_review, q, args.directory)
                for kind,q,_ in inputs(args.archive,args.dev_root) if kind=="count"]
        for job in jobs:
            job.result()
