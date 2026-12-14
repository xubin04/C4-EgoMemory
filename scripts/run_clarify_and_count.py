"""Unified visual clarification and event counting pilot CLI."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.clarify import VisualReview, clarified_input, guarded_followup, needs_count
from egomemory.datasets import PublicGroundVQAQuestion, load_groundvqa_split
from egomemory.service import ACService
from egomemory.video import VideoTimeline
from egomemory.vlm import QwenACAnswerer


def _save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_pilot_cases(archive: Path, dev_root: Path):
    with zipfile.ZipFile(archive) as z:
        groups = json.loads(z.read("data_qaEgo4D/dev/groundvqa-c4-short-dev-20.json"))
        paired = json.loads(z.read("data_qaEgo4D/dev/ambiguity_dev.json"))
    index = {v["video_path"]: v for v in groups}

    def to_public(x: dict, path: str) -> PublicGroundVQAQuestion:
        v = index[path]
        video = (dev_root / path).resolve()
        return PublicGroundVQAQuestion(
            "", "dev", v["video_id"], video, float(v["duration"]), float(x["query_time_sec"]), x["question"], tuple(x["choices"])
        )

    cases = []
    for v in groups:
        for x in v["conversations"]:
            if needs_count(x["question"]):
                cases.append(("count", to_public(x, v["video_path"]), x))
    for x in paired:
        cases.append(("dialog", to_public(x["input"], x["input"]["video_path"]), x["annotation"]))
    return [(kind, replace(q, question_id=f"pilot_{n:03d}"), priv) for n, (kind, q, priv) in enumerate(cases, 1)]


def cmd_prepare(args: argparse.Namespace) -> None:
    videos = load_groundvqa_split(args.dev_json, split="dev")
    count = sum(1 for v in videos for s in v.samples if needs_count(s.public.question))
    print(json.dumps({"videos": len(videos), "count_questions": count}, indent=2))


def cmd_clarify(args: argparse.Namespace) -> None:
    cases = [c for c in _load_pilot_cases(args.archive, args.dev_root) if c[0] == "dialog"]

    def run_dialog(q: PublicGroundVQAQuestion) -> None:
        tl = VideoTimeline.from_video(q.video_path)
        review = VisualReview(tl, args.directory / "inspect")
        ask, result = review.clarify(q)
        _save(args.directory / "router" / f"{q.question_id}.json", {"ask": ask, **result})
        sel = ACService(q.video_id, tl, m1_frames=64).select_evidence(q.query_time, q.question, "M1")
        ans = QwenACAnswerer(args.directory / "answer").answer(q.answerer_item(), sel, tl)
        _save(args.directory / "direct" / f"{q.question_id}.json", {**asdict(ans), "times": sel.point_timestamps})

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for f in as_completed([pool.submit(run_dialog, q) for _, q, _ in cases]):
            f.result()
    print(f"Completed clarify pilot for {len(cases)} dialog items.")


def cmd_count(args: argparse.Namespace) -> None:
    cases = [c for c in _load_pilot_cases(args.archive, args.dev_root) if c[0] == "count"]

    def run_count(q: PublicGroundVQAQuestion) -> None:
        tl = VideoTimeline.from_video(q.video_path)
        review = VisualReview(tl, args.directory / "inspect")
        bounds, proposal = review.locate_count(q)
        _save(args.directory / "locate" / f"{q.question_id}.json", {"bounds": bounds, **proposal})
        result = review.count_events(q, bounds)
        _save(args.directory / "review_localize" / f"{q.question_id}.json", result)

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for f in as_completed([pool.submit(run_count, q) for _, q, _ in cases]):
            f.result()
    print(f"Completed count pilot for {len(cases)} counting items.")


def cmd_score(args: argparse.Namespace) -> None:
    expected_hash = hashlib.sha256(args.archive.read_bytes()).hexdigest()
    if (args.directory / "archive.sha256").read_text(encoding="utf-8") != expected_hash:
        raise ValueError("Archive SHA-256 mismatch")
    dialogs = []
    for kind, q, private in _load_pilot_cases(args.archive, args.dev_root):
        if kind != "dialog":
            continue
        gold = "ABCD"[q.choices.index(private["answer"])]
        base = json.loads((args.directory / "direct" / f"{q.question_id}.json").read_text("utf-8"))
        ask = json.loads((args.directory / "router" / f"{q.question_id}.json").read_text("utf-8"))["ask"]
        proposed = guarded_followup(q.question, ask)
        dialogs.append(
            {
                "id": q.question_id,
                "gold": gold,
                "direct": base["answer"],
                "ambiguous": private["is_ambiguous"],
                "guarded": bool(proposed),
            }
        )
    args.output.mkdir(parents=True, exist_ok=True)
    if dialogs:
        with (args.output / "clarification_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dialogs[0]))
            writer.writeheader()
            writer.writerows(dialogs)
    print(json.dumps({"dialogs": len(dialogs)}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Audit dev questions for counting/clarification patterns")
    p_prep.add_argument("--dev-json", type=Path, required=True)
    p_prep.set_defaults(func=cmd_prepare)

    for name, fn, help_txt in (
        ("clarify", cmd_clarify, "Run visual ambiguity clarification pilot"),
        ("count", cmd_count, "Run visual localization and counting pilot"),
    ):
        p = sub.add_parser(name, help=help_txt)
        p.add_argument("archive", type=Path)
        p.add_argument("dev_root", type=Path)
        p.add_argument("directory", type=Path)
        p.add_argument("--workers", type=int, default=2)
        p.set_defaults(func=fn)

    p_score = sub.add_parser("score", help="Offline scorer for visual clarification & counting pilot")
    p_score.add_argument("archive", type=Path)
    p_score.add_argument("dev_root", type=Path)
    p_score.add_argument("directory", type=Path)
    p_score.add_argument("output", type=Path)
    p_score.set_defaults(func=cmd_score)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
