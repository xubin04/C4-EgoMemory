"""A paired 64-frame control: change sampling scope, leave the MCQ prompt intact."""
from pilot_visual_review import (Path, argparse, inputs, VideoTimeline, ThreadPoolExecutor, save,
                                 QwenACAnswerer, asdict)
from egomemory.strategies import EvidenceSelection


def window(q, directory):
    timeline = VideoTimeline.from_video(q.video_path)
    start = max(0, q.query_time - 45)
    times = [start + i * (q.query_time - start) / 63 for i in range(64)]
    assert max(times) <= q.query_time
    selection = EvidenceSelection(strategy="local_64", point_timestamps=times)
    model = QwenACAnswerer(directory / "answer", provider="siliconflow")
    result = model.answer(q.answerer_item(), selection, timeline)
    save(directory / "recent_mcq" / (q.question_id + ".json"), dict(times=times, **asdict(result)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("archive", "dev_root", "directory"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(window, q, args.directory)
                for kind,q,_ in inputs(args.archive,args.dev_root) if kind=="count"]
        for job in jobs:
            job.result()
