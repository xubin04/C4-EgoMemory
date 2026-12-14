"""Audit the new archive without sending test items to a model. Never edit originals."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomemory.qaego4d import load_groundvqa_split
from egomemory.video_reader import VideoTimeline
from egomemory.visual_review import needs_count


def clean_question(q, duration):
    problems = []
    t = q["query_time_sec"]
    if 0 < t - duration <= 0.501:
        problems.append(("clipped_rounding", f"{t} -> {duration:.4f}"))
        q["query_time_sec"] = duration
    if q["question"] == "Where was the drill before I picked it up?" and \
            q["choices"][2] == "qn the workbench" and q["answer"] == "on the workbench":
        q["choices"][2] = "on the workbench"
        problems.append(("option_typo", "qn -> on"))
    for k, text in enumerate(q["choices"]):
        if " ".join(text.split()) == q["answer"] and text != q["answer"]:
            q["choices"][k] = q["answer"]
            problems.append(("option_spacing", "normalized whitespace"))
    for start, end in q["temporal_windows"]:
        if end > q["query_time_sec"]:
            problems.append(("review_window", f"query {t}, window {start}-{end}"))
    return problems


def prepare(archive, videos, output):
    stats, issues = {}, []
    def flag(sp, key, issue, detail):
        issues.append(dict(split=sp, item=key, issue=issue, detail=detail))
    with zipfile.ZipFile(archive) as z:
        for sp in ("dev", "test"):
            folder = output / sp
            folder.mkdir(exist_ok=True, parents=True)
            name = f"groundvqa-c4-short-{sp}-{'20' if sp=='dev' else '150'}.json"
            groups = json.loads(z.read(f"data_qaEgo4D/{sp}/" + name))
            pairs = json.loads(z.read(f"data_qaEgo4D/{sp}/ambiguity_{sp}.json"))
            media = {}
            by_pair = defaultdict(list)
            for v in groups:
                video = (videos / sp / v["video_path"]).resolve()
                if not video.is_relative_to((videos / sp).resolve()):
                    raise ValueError("Unsafe video path")
                length = VideoTimeline.from_video(video).end
                if abs(length-v["duration"]) > .02:
                    raise ValueError(f"Duration mismatch for {video.name}")
                media[v["video_path"]] = (Path(os.path.relpath(video, folder)).as_posix(), length)
                v["video_path"] = media[v["video_path"]][0]
                for j, q in enumerate(v["conversations"], 1):
                    for issue, detail in clean_question(q, v["duration"]):
                        flag(sp, f"{video.stem} q{j}", issue, detail)
            path = folder / name
            path.write_text(json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf8")
            load_groundvqa_split(path, split=sp)
            for row in pairs:
                key = row["pair_id"]
                u, ann = row["input"], row["annotation"]
                u["video_path"], length = media[u["video_path"]]
                t = u["query_time_sec"]
                choices = u["choices"]
                if not 0 <= t <= length or len(set(choices)) != 4 or ann["answer"] not in choices:
                    raise ValueError(row["id"])
                by_pair[key].append(row)
                ids = {c["id"]: c for c in ann["candidates"]}
                if ids[ann["intended_candidate_id"]]["answer"] != ann["answer"]:
                    raise ValueError("Inconsistent intended answer")
                if not set(ann["plausible_candidate_ids"]).issubset(ids):
                    raise ValueError("Unknown candidate")
                if not ann["is_ambiguous"]:
                    continue
                if not ann.get("clarification_question"):
                    flag(sp, key, "optional_followup_missing", "reply available; no reference follow-up")
                for c in ann["candidates"]:
                    if c["answer"] not in choices:
                        flag(sp, key, "candidate_not_in_choices", "check alternative answer or allow free text")
                    for start, end in c["temporal_windows"]:
                        if not 0 <= start < end <= t:
                            flag(sp, key, "candidate_outside_history", f"query {t}, candidate {start}-{end}")
            for key, duo in by_pair.items():
                if len(duo) != 2 or {r["annotation"]["is_ambiguous"] for r in duo} != {True,False}:
                    raise ValueError(key)
                if any(duo[0]["input"][k] != duo[1]["input"][k] for k in ("video_path","query_time_sec","choices")):
                    flag(sp, key, "unmatched_pair", "inputs differ beyond question")
            (folder / f"ambiguity_{sp}.json").write_text(json.dumps(pairs,ensure_ascii=False,indent=2),encoding="utf8")
            qa = [q for v in groups for q in v["conversations"]]
            stats[sp] = dict(videos=len(groups), questions=len(qa), count_by_pattern=sum(needs_count(q["question"]) for q in qa),
                             pairs=len(by_pair), variants=len(pairs), issues=Counter(i["issue"] for i in issues if i["split"]==sp))
    stats["zip_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    (output/"audit.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    with (output/"checks.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["split","item","issue","detail"])
        w.writeheader()
        w.writerows(issues)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for opt in ("archive", "videos", "output"):
        parser.add_argument(opt, type=Path)
    args = parser.parse_args()
    print(prepare(args.archive, args.videos, args.output))
