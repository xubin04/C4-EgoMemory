"""Jake benchmark data boundary. No gold fields are part of a Query."""

from __future__ import annotations

import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Query:
    id: str
    day: int
    time: str
    question: str
    chinese: str
    choices: tuple[str, ...]

    def prompt(self):
        return "\n".join(f"{k}. {v}" for k, v in zip("ABCD", self.choices))


def day_number(value):
    if not re.fullmatch(r"DAY[1-7]", value, re.IGNORECASE):
        raise ValueError("Invalid date")
    return int(value[-1])


def seconds(code):
    # 30 s grid boundaries do not need FF conversion. Discard the fractional
    # part of a query conservatively, including inconsistent FF >=20.
    if not re.fullmatch(r"(?:[01]\d|2[0-3])[0-5]\d[0-5]\d\d\d", code):
        raise ValueError(f"Invalid time {code}")
    return int(code[:2]) * 3600 + int(code[2:4]) * 60 + int(code[4:6])


def stamp(sec):
    return f"{sec // 3600:02}{sec // 60 % 60:02}{sec % 60:02}00"


def public_query(record):
    now = record["query_time"]
    seconds(now["time"])
    return Query(
        str(record["ID"]),
        day_number(now["date"]),
        now["time"],
        record["question"],
        record["question_chinese"],
        tuple(record[f"choice_{c}"] for c in "abcd"),
    )


def read_public(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    return [Query(**dict(row, choices=tuple(row["choices"]))) for row in rows]


def read_srt(path):
    offset = seconds(path.stem.split("_")[-1]) * 1000

    def ms(value):
        h, m, s, f = map(int, re.split("[:,.]", value))
        return offset + ((h * 60 + m) * 60 + s) * 1000 + f

    for block in re.split(r"\n\s*\n", path.read_text(encoding="utf-8-sig").strip()):
        index, interval, *lines = block.splitlines()
        a, b = map(ms, interval.split(" --> "))
        if a >= b or not lines:
            raise ValueError(f"Malformed subtitle {path.name} #{index}")
        yield a, b, index.strip(), lines


def prepare(root):
    """Associate each sentence with the native video in which it finishes."""
    inventory = json.loads((root / "inventory.json").read_bytes())
    for name, checksum in inventory["sha256"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {name}")
    qa = json.loads((root / "EgoLifeQA/EgoLifeQA_A1_JAKE.json").read_bytes())
    public = [public_query(r) for r in qa]
    if len({q.id for q in public}) != len(public):
        raise ValueError("Duplicate ID")
    with (root / "public.jsonl").open("w", encoding="utf8") as stream:
        for q in public:
            print(json.dumps(asdict(q), ensure_ascii=False), file=stream)
    starts = defaultdict(list)
    bank = {}
    counts = Counter()
    for path in sorted(inventory["videos"]):
        day = day_number(path.split("/")[1])
        code = Path(path).stem.split("_")[-1]
        # Partial first files start off-grid. Ignore their incomplete first second.
        start = seconds(code) + int(code[-2:] != "00")
        end = (seconds(code) // 30 + 1) * 30
        if start >= end or (day, start) in bank:
            counts["subsecond_or_duplicate"] += 1
            continue
        if starts[day] and bank[day, starts[day][-1]]["end"] > start:
            raise ValueError("Overlapping video inventory")
        starts[day].append(start)
        bank[day, start] = {
            "day": day,
            "start": start,
            "end": end,
            "source": path,
            "id": f"DAY{day}-{code}-{stamp(end)}",
            "cues": [],
        }
    for name in sorted(inventory["sha256"]):
        if not name.endswith(".srt"):
            continue
        path = root / name
        day = day_number(path.parent.name)
        kind = "visual" if "DenseCaption" in name else "audio"
        for a, b, idx, lines in read_srt(path):
            counts[kind] += 1
            i = bisect_right(starts[day], (b - 1) // 1000) - 1
            if i < 0:
                counts["unassigned"] += 1
                continue
            clip = bank[day, starts[day][i]]
            if b > clip["end"] * 1000:
                counts["unassigned"] += 1
                continue
            if a < clip["start"] * 1000:
                # Do not join speech across a recording gap.
                if i == 0 or bank[day, starts[day][i - 1]]["end"] != clip["start"]:
                    counts["unassigned"] += 1
                    continue
                counts["crossing"] += 1
            clip["cues"].append(
                {
                    "start_ms": a,
                    "end_ms": b,
                    "kind": kind,
                    "cue": f"{path.stem}:{idx}",
                    "text": lines[0],
                    "translation": " ".join(lines[1:]),
                }
            )
    with (root / "clips.jsonl").open("w", encoding="utf8") as stream:
        for clip in bank.values():
            clip["cues"].sort(key=lambda c: c["end_ms"])
            if not clip["cues"]:
                counts["empty"] += 1
            print(json.dumps(clip, ensure_ascii=False), file=stream)
    return dict(counts, questions=len(public), files=len(bank), days=len(starts))


def eligible(clip, q):
    return (clip["day"], clip["end"]) <= (q.day, seconds(q.time))


def caption(clip, kind="both", english=False):
    return "\n".join(
        (c["translation"] if english and c["translation"] else c["text"])
        for c in clip["cues"]
        if kind in ("both", c["kind"])
    )


def load_clips(root):
    rows = [
        json.loads(s)
        for s in (root / "clips.jsonl").read_text(encoding="utf8").splitlines()
    ]
    for clip in rows:
        if any(c["end_ms"] > clip["end"] * 1000 for c in clip["cues"]):
            raise ValueError("Unsafe subtitle")
    return rows
