"""Public dataset loaders and anti-leakage schemas for GroundVQA and EgoLifeQA."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Iterable, Iterator, Sequence

LETTERS = ("A", "B", "C", "D")

_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    "put": ("place", "set down"),
    "placed": ("put", "set"),
    "picked up": ("took", "grabbed", "lifted"),
    "drill": ("screwdriver", "power tool"),
    "cup": ("mug", "glass"),
    "table": ("counter", "workbench", "desk"),
    "fridge": ("refrigerator",),
    "trash": ("garbage", "bin"),
}


def expand_retrieval_query(query: str) -> list[str]:
    base = " ".join(str(query or "").split())
    if not base:
        return []
    variants = [base]
    lower = base.lower()
    for term, synonyms in _QUERY_ALIASES.items():
        if re.search(rf"\b{re.escape(term)}\b", lower):
            for syn in synonyms:
                replaced = re.sub(rf"\b{re.escape(term)}\b", syn, lower)
                if replaced not in variants:
                    variants.append(replaced)
    return variants


@dataclass(frozen=True)
class PublicGroundVQAQuestion:
    question_id: str
    split: str
    video_id: str
    video_path: Path
    duration: float
    query_time: float
    question: str
    choices: tuple[str, ...]

    def answerer_item(self) -> dict[str, Any]:
        padded = list(self.choices) + [""] * max(0, 4 - len(self.choices))
        return {
            "ID": self.question_id,
            "query_time": self.query_time,
            "question": self.question,
            "choice_a": padded[0],
            "choice_b": padded[1],
            "choice_c": padded[2],
            "choice_d": padded[3],
        }


@dataclass(frozen=True)
class GroundVQAGroundTruth:
    answer: str
    answer_letter: str
    temporal_windows: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class GroundVQASample:
    public: PublicGroundVQAQuestion
    ground_truth: GroundVQAGroundTruth


@dataclass(frozen=True)
class GroundVQAVideo:
    video_id: str
    video_path: Path
    duration: float
    samples: tuple[GroundVQASample, ...]


def load_groundvqa_split(path: Path, split: str | None = None) -> list[GroundVQAVideo]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    resolved_split = split or Path(path).parent.name
    base_dir = Path(path).resolve().parent
    videos: list[GroundVQAVideo] = []
    for entry in payload:
        video_id = str(entry["video_id"])
        raw_vpath = Path(entry["video_path"])
        video_path = raw_vpath if raw_vpath.is_absolute() else (base_dir / raw_vpath).resolve()
        duration = float(entry["duration"])
        samples: list[GroundVQASample] = []
        for idx, conv in enumerate(entry.get("conversations", []), start=1):
            choices = tuple(str(c) for c in conv["choices"])
            answer = str(conv["answer"])
            if answer in choices:
                choice_idx = choices.index(answer)
            else:
                norm_ans = " ".join(answer.split())
                norm_choices = [" ".join(c.split()) for c in choices]
                if norm_ans not in norm_choices:
                    raise ValueError(f"Answer {answer!r} missing from choices in {video_id} q{idx}")
                choice_idx = norm_choices.index(norm_ans)
            letter = LETTERS[choice_idx]
            query_time = min(duration, float(conv.get("query_time_sec", duration)))
            windows = tuple((float(s), float(e)) for s, e in conv.get("temporal_windows", []))
            qid = str(conv.get("question_id") or f"{video_id}_q{idx:02d}")
            public = PublicGroundVQAQuestion(
                question_id=qid,
                split=resolved_split,
                video_id=video_id,
                video_path=video_path,
                duration=duration,
                query_time=query_time,
                question=str(conv["question"]),
                choices=choices,
            )
            truth = GroundVQAGroundTruth(
                answer=answer,
                answer_letter=letter,
                temporal_windows=windows,
            )
            samples.append(GroundVQASample(public=public, ground_truth=truth))
        videos.append(
            GroundVQAVideo(
                video_id=video_id,
                video_path=video_path,
                duration=duration,
                samples=tuple(samples),
            )
        )
    return videos


def iter_samples(videos: Iterable[GroundVQAVideo]) -> Iterator[GroundVQASample]:
    for video in videos:
        yield from video.samples


def evidence_window_hit(
    selection: Any,
    windows: Sequence[tuple[float, float]],
    tolerance: float = 0.0,
) -> bool:
    if not windows:
        return False
    for pt in getattr(selection, "point_timestamps", ()) or ():
        for start, end in windows:
            if start - tolerance <= pt <= end + tolerance:
                return True
    for a, b in getattr(selection, "interval_timestamps", ()) or ():
        for start, end in windows:
            if min(b, end + tolerance) > max(a, start - tolerance):
                return True
    bundle = getattr(selection, "evidence_bundle", None)
    if bundle is not None:
        for clip in getattr(bundle, "clips", ()) or ():
            a, b = float(clip.start_time), float(clip.end_time)
            for start, end in windows:
                if min(b, end + tolerance) > max(a, start - tolerance):
                    return True
    return False


# --- EgoLifeQA (A1_JAKE) public queries and SRT bank helpers ---

@dataclass(frozen=True)
class Query:
    id: str
    day: int
    time: str
    question: str
    choices: dict[str, str]


def day_number(value: str) -> int:
    match = re.fullmatch(r"DAY([1-7])", str(value).strip(), re.IGNORECASE)
    if not match:
        raise ValueError(f"Expected DAY1..DAY7, got {value!r}")
    return int(match.group(1))


def seconds(value: str) -> int:
    text = str(value).strip()
    if re.fullmatch(r"\d{8}", text):
        hh, mm, ss, ff = int(text[:2]), int(text[2:4]), int(text[4:6]), int(text[6:8])
        if mm >= 60 or ss >= 60 or ff >= 60:
            raise ValueError(f"Invalid timestamp code {value!r}")
        return hh * 3600 + mm * 60 + ss
    if re.fullmatch(r"\d{6}", text):
        hh, mm, ss = int(text[:2]), int(text[2:4]), int(text[4:6])
        return hh * 3600 + mm * 60 + ss
    raise ValueError(f"Unsupported EgoLife timestamp {value!r}")


def stamp(sec: int) -> str:
    if sec < 0:
        raise ValueError(f"Negative seconds: {sec}")
    hh, rem = divmod(int(sec), 3600)
    mm, ss = divmod(rem, 60)
    return f"{hh:02d}{mm:02d}{ss:02d}00"


def public_query(record: dict[str, Any]) -> Query:
    qt = record["query_time"]
    return Query(
        id=str(record["ID"]),
        day=day_number(qt["date"]),
        time=str(qt["time"]),
        question=str(record["question"]),
        choices={
            "A": str(record["choice_a"]),
            "B": str(record["choice_b"]),
            "C": str(record["choice_c"]),
            "D": str(record["choice_d"]),
        },
    )


def read_public(path: Path) -> list[Query]:
    return [
        public_query(json.loads(line))
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _srt_ms(token: str) -> int:
    hh, mm, ss, ms = re.split(r"[:,]", token.strip())
    return (int(hh) * 3600 + int(mm) * 60 + int(ss)) * 1000 + int(ms)


def read_srt(path: Path) -> list[dict[str, Any]]:
    raw = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return []
    blocks = re.split(r"\r?\n\r?\n+", raw)
    cues: list[dict[str, Any]] = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        timing_idx = 1 if "-->" in lines[1] else 0
        if "-->" not in lines[timing_idx]:
            continue
        left, right = [part.strip() for part in lines[timing_idx].split("-->", 1)]
        text = " ".join(lines[timing_idx + 1 :])
        cues.append(
            {
                "start_ms": _srt_ms(left),
                "end_ms": _srt_ms(right),
                "text": text,
            }
        )
    return cues


def eligible(clip: dict[str, Any], q: Query) -> bool:
    return (int(clip["day"]), int(clip["end"])) <= (q.day, seconds(q.time))


def caption(clip: dict[str, Any], kind: str = "both") -> str:
    cues = clip.get("cues", [])
    if kind in ("audio", "transcript"):
        selected = [c for c in cues if c.get("kind") == "audio"]
    elif kind == "visual":
        selected = [c for c in cues if c.get("kind") == "visual"]
    else:
        selected = cues
    return " ".join(str(c.get("text", "")).strip() for c in selected if str(c.get("text", "")).strip())


def load_clips(root: Path) -> list[dict[str, Any]]:
    path = Path(root) / "clips.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def prepare(root: Path) -> dict[str, Any]:
    root = Path(root)
    qa_path = root / "EgoLifeQA/EgoLifeQA_A1_JAKE.json"
    raw_qa = json.loads(qa_path.read_text(encoding="utf-8"))
    public_lines = [
        json.dumps(
            {
                "ID": str(item["ID"]),
                "query_time": item["query_time"],
                "question": item["question"],
                "choice_a": item["choice_a"],
                "choice_b": item["choice_b"],
                "choice_c": item["choice_c"],
                "choice_d": item["choice_d"],
            },
            ensure_ascii=False,
        )
        for item in raw_qa
    ]
    (root / "public.jsonl").write_text("\n".join(public_lines) + "\n", encoding="utf-8")

    clips_rows: list[dict[str, Any]] = []
    for srt_kind, folder_name in (("visual", "DenseCaption"), ("audio", "Transcript")):
        folder = root / "EgoLifeCap" / folder_name / "A1_JAKE"
        if not folder.exists():
            continue
        for srt in sorted(folder.rglob("*.srt")):
            day = day_number(srt.parent.name)
            code = srt.stem.split("_")[-1]
            start = seconds(code)
            for cue_idx, cue in enumerate(read_srt(srt), start=1):
                end_sec = start + 30
                clips_rows.append(
                    {
                        "id": f"DAY{day}-{code}-{stamp(end_sec)}",
                        "day": day,
                        "start": start,
                        "end": end_sec,
                        "source": str(srt.relative_to(root).as_posix()),
                        "cues": [
                            {
                                "kind": srt_kind,
                                "cue": f"{srt.stem}_{cue_idx}",
                                "text": cue["text"],
                                "translation": "",
                                "start_ms": start * 1000 + cue["start_ms"],
                                "end_ms": min(end_sec * 1000, start * 1000 + cue["end_ms"]),
                            }
                        ],
                    }
                )
    merged: dict[str, dict[str, Any]] = {}
    for row in clips_rows:
        existing = merged.get(row["id"])
        if existing is None:
            merged[row["id"]] = row
        else:
            existing["cues"].extend(row["cues"])
    ordered = sorted(merged.values(), key=lambda r: (r["day"], r["start"]))
    (root / "clips.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + ("\n" if ordered else ""),
        encoding="utf-8",
    )
    return {"public": len(public_lines), "clips": len(ordered)}
