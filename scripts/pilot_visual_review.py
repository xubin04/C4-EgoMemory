"""Run the development-only visual pilot. The simulator and scorer stay outside inference."""
from pathlib import Path
import argparse
import json
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomemory.ac_service import ACService
from egomemory.qaego4d import PublicGroundVQAQuestion
from egomemory.qa_answerer import QwenACAnswerer
from egomemory.video_reader import VideoTimeline
from egomemory.visual_review import VisualReview, needs_count, clarified_input


def inputs(archive, dev_root):
    with zipfile.ZipFile(archive) as z:
        groups = json.loads(z.read("data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json"))
        paired = json.loads(z.read("data_qaEgo4D/dev/ambiguity_dev.json"))
    index = {v["video_path"]: v for v in groups}
    def public(x, path):
        v = index[path]
        video = (dev_root / path).resolve()
        if not video.is_relative_to(dev_root.resolve()):
            raise ValueError("Outside dev directory")
        t = float(x["query_time_sec"])
        if not 0 < t <= v["duration"]:
            raise ValueError("Invalid query time")
        return PublicGroundVQAQuestion("", "dev", v["video_id"], video, v["duration"],
                                       t, x["question"], tuple(x["choices"]))
    cases = []
    for v in groups:
        for x in v["conversations"]:
            if needs_count(x["question"]):
                cases.append(("count", public(x, v["video_path"]), x))
    for x in paired:
        cases.append(("dialog", public(x["input"], x["input"]["video_path"]), x["annotation"]))
    return [(kind, replace(q, question_id=f"pilot_{n:03}"), private)
            for n,(kind,q,private) in enumerate(cases, 1)]


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def run_case(kind, q, directory):
    timeline = VideoTimeline.from_video(q.video_path)
    review = VisualReview(timeline, directory / "inspect")
    if kind == "dialog":
        ask, result = review.clarify(q)
        save(directory / "router" / (q.question_id + ".json"), dict(ask=ask, **result))
    else:
        bounds, proposal = review.locate_count(q)
        save(directory / "locate" / (q.question_id + ".json"), dict(bounds=bounds, **proposal))
    direct(q, directory, "direct")


def direct(q, directory, name):
    timeline = VideoTimeline.from_video(q.video_path)
    service = ACService(q.video_id, timeline, m1_frames=64)
    selection = service.select_evidence(q.query_time, q.question, "M1")
    client = QwenACAnswerer(directory / "answer", provider="siliconflow")
    result = client.answer(q.answerer_item(), selection, timeline)
    save(directory / name / (q.question_id + ".json"),
         dict(**asdict(result), times=selection.point_timestamps))


def simulate(q, reply, directory):
    # No pairing IDs, clearer counterpart, candidates or intended answer enter the QA prompt.
    updated = clarified_input(q, reply)
    direct(updated, directory, "reply")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("dev_root", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    cases = inputs(args.archive, args.dev_root)
    d = args.directory
    import hashlib
    hash_path = d / "archive.sha256"
    digest = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if hash_path.exists() and hash_path.read_text() != digest:
        raise ValueError("Use a fresh directory for a different archive")
    d.mkdir(exist_ok=True, parents=True)
    hash_path.write_text(digest)
    def batch(pool, jobs):
        issues = []
        for f in as_completed(jobs):
            if f.exception():
                ex = f.exception()
                print(jobs[f], type(ex).__name__, getattr(ex, "status_code", ""), flush=True)
                issues.append(jobs[f])
            else:
                print(jobs[f], "done", flush=True)
        return issues
    with ThreadPoolExecutor(args.workers) as pool:
        issues = batch(pool, {pool.submit(run_case,kind,q,d):q.question_id for kind,q,_ in cases})
        if issues:
            raise RuntimeError(issues)
        # Collect a controlled follow-up for every case, even if the model declined.
        # The automatic policy uses these responses only for cases routed to ask.
        issues = batch(pool, {pool.submit(simulate,q,a["clarification_reply"],d):q.question_id
                              for kind,q,a in cases if kind=="dialog"})
        if issues:
            raise RuntimeError(issues)


if __name__ == "__main__":
    main()
