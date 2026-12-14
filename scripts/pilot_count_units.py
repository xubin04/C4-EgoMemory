"""Experimental unit-aware MCQ with fixed candidate texts and two matched frame budgets."""
from pilot_visual_review import Path, argparse, inputs, VideoTimeline, VisualReview, ThreadPoolExecutor, save

def units(q, d, recent):
    r = VisualReview(VideoTimeline.from_video(q.video_path), d / "inspect")
    lo = max(0, q.query_time-45) if recent else 0
    times = [lo+(q.query_time-lo)*i/63 for i in range(64)]
    options = "\n".join(f"{k}. {text}" for k,text in zip("ABCD", q.choices))
    result = r.inspect(q, """Look closely at the most recent complete relevant episode. Ignore earlier,
unrelated activities with similar objects. Solve this counting problem by comparing successive states.
The question may count distinct objects or repeated completed actions. Decide which.
For sheets, start with the first sheet in view and add one only when a DIFFERENT sheet is revealed.
Do not count the cover, a sheet's back, repeated frames, or a reversal of the same movement.
For screws, count different screw sites within the same assembly step, not motor bursts,
removing parts, positioning the tool, or release of the same screw. A change of target matters.
Select the option supported best by the visible evidence, even if uncertain. Use JSON only:
{"choice":"A/B/C/D","changes":[frame numbers of independent transitions only],
"reason":"one short explanation of the observed count","uncertain":true or false}.
Options:
""" + options, times, side=512, limit=480)
    raw = result["result"]
    result["answer"] = raw.get("choice") if raw.get("choice") in ("A","B","C","D") else "UNKNOWN"
    save(d/("units_recent" if recent else "units_full")/(q.question_id+".json"),result)
    print(q.question_id, recent, result["answer"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("archive","dev_root","directory"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(units,q,args.directory,recent)
                for kind,q,_ in inputs(args.archive,args.dev_root) if kind=="count" for recent in (True,False)]
        for job in jobs:
            job.result()
