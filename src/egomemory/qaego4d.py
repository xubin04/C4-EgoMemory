from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

from .strategies import EvidenceSelection
from .time_utils import format_clock


LETTERS = "ABCD"


_QUERY_ALIASES = {
    "file": "folder document papers",
    "papers": "paper documents files",
    "remote control": "remote controller",
    "books": "book",
    "basket": "bin container",
    "phone": "smartphone mobile phone",
    "spanner": "wrench hand tool",
    "drill": "power drill cordless drill",
    "lawn mower": "lawnmower mower",
    "screws": "screw bolts fasteners",
    "towel": "cloth rag towel",
    "carpet": "rug mat carpet",
    "shoes": "shoe footwear",
    "put": "put placed set down",
    "place": "place placed set down",
    "pick": "pick picked picked up lifted",
    "carried": "carry carried moved",
    "read": "read reading looked through flipped through",
    "close": "close closed shut",
    "opened": "open opened",
}


def expand_retrieval_query(question: str) -> str:
    """Public-only lexical re-querying for caption vocabulary mismatch.

    This is intentionally small and deterministic.  It never uses choices, answers,
    temporal windows, or hidden annotations.
    """
    normalized = question.casefold()
    expansions = [
        aliases for phrase, aliases in _QUERY_ALIASES.items() if phrase in normalized
    ]
    return " ".join([question, *expansions]).strip()


@dataclass(frozen=True)
class PublicGroundVQAQuestion:
    question_id: str
    split: str
    video_id: str
    video_path: Path
    duration: float
    query_time: float
    question: str
    choices: tuple[str, str, str, str]

    @property
    def retrieval_query(self) -> str:
        """Public, question-only retrieval text.

        Distractor choices are intentionally excluded from text retrieval because
        they can inject unrelated object/location terms.  All four choices remain
        available to the shared final answerer.
        """
        return self.question

    def retrieval_query_text(self, mode: str = "expanded") -> str:
        if mode == "question":
            return self.question
        if mode == "question_choices":
            return " ".join([self.question, *self.choices])
        if mode == "expanded":
            return expand_retrieval_query(self.question)
        raise ValueError(f"unsupported retrieval query mode: {mode}")

    def answerer_item(self) -> dict[str, Any]:
        item: dict[str, Any] = {
            "ID": self.question_id,
            "query_time": {"date": "DAY1", "time": format_clock(self.query_time)},
            "question": self.question,
            "question_chinese": "",
            "trigger": "",
            "trigger_chinese": "",
        }
        for letter, choice in zip("abcd", self.choices):
            item[f"choice_{letter}"] = choice
            item[f"choice_{letter}_chinese"] = ""
        return item


@dataclass(frozen=True)
class GroundVQAGroundTruth:
    answer_text: str
    answer_letter: str
    temporal_windows: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class GroundVQASample:
    public: PublicGroundVQAQuestion
    ground_truth: GroundVQAGroundTruth


@dataclass(frozen=True)
class GroundVQAVideo:
    split: str
    video_id: str
    video_path: Path
    duration: float
    samples: tuple[GroundVQASample, ...]


def _answer_letter(answer: str, choices: tuple[str, ...]) -> str:
    matches = [
        index
        for index, choice in enumerate(choices)
        if choice.strip().casefold() == answer.strip().casefold()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"answer {answer!r} must match exactly one choice; matches={matches}"
        )
    return LETTERS[matches[0]]


def _windows(value: Any, duration: float) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, list) or not value:
        raise ValueError("temporal_windows must be a non-empty list")
    output = []
    for window in value:
        if not isinstance(window, list) or len(window) != 2:
            raise ValueError(f"invalid temporal window: {window!r}")
        start, end = map(float, window)
        if start < 0 or end <= start or end > duration + 1e-3:
            raise ValueError(
                f"temporal window {start}--{end} is outside video duration {duration}"
            )
        output.append((start, min(end, duration)))
    return tuple(output)


def load_groundvqa_split(path: str | Path, split: str | None = None) -> list[GroundVQAVideo]:
    """Load grouped GroundVQA JSON while keeping public inputs and labels separate."""
    path = Path(path)
    split = split or path.parent.name
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("GroundVQA root must be a list of video records")
    videos = []
    seen_ids: set[str] = set()
    for video_index, record in enumerate(records, start=1):
        video_id = str(record["video_id"])
        if video_id in seen_ids:
            raise ValueError(f"duplicate video_id: {video_id}")
        seen_ids.add(video_id)
        duration = float(record["duration"])
        video_path = (path.parent / str(record["video_path"])).resolve()
        if not video_path.exists():
            raise FileNotFoundError(video_path)
        samples = []
        for question_index, raw in enumerate(record.get("conversations") or [], start=1):
            choices = tuple(str(item) for item in raw.get("choices") or [])
            if len(choices) != 4:
                raise ValueError(f"{video_path.name} q{question_index} must have four choices")
            answer = str(raw["answer"])
            query_time = float(raw.get("query_time_sec", duration))
            if not 0 <= query_time <= duration + 1e-3:
                raise ValueError(
                    f"query_time {query_time} is outside {video_path.name} duration {duration}"
                )
            question_id = f"{split}_{video_path.stem}_q{question_index:03d}"
            public = PublicGroundVQAQuestion(
                question_id=question_id,
                split=split,
                video_id=video_id,
                video_path=video_path,
                duration=duration,
                query_time=min(query_time, duration),
                question=str(raw["question"]),
                choices=choices,  # type: ignore[arg-type]
            )
            truth = GroundVQAGroundTruth(
                answer_text=answer,
                answer_letter=_answer_letter(answer, choices),
                temporal_windows=_windows(raw["temporal_windows"], duration),
            )
            samples.append(GroundVQASample(public=public, ground_truth=truth))
        videos.append(
            GroundVQAVideo(
                split=split,
                video_id=video_id,
                video_path=video_path,
                duration=duration,
                samples=tuple(samples),
            )
        )
    return videos


def iter_samples(videos: Iterable[GroundVQAVideo]) -> Iterable[GroundVQASample]:
    for video in videos:
        yield from video.samples


def evidence_window_hit(
    selection: EvidenceSelection,
    windows: Iterable[tuple[float, float]],
    tolerance: float = 0.0,
) -> bool:
    """Return whether selected evidence intersects any accepted evidence interval."""
    for target_start, target_end in windows:
        expanded_start = target_start - tolerance
        expanded_end = target_end + tolerance
        if any(expanded_start <= point <= expanded_end for point in selection.point_timestamps):
            return True
        for start, end in selection.interval_timestamps:
            if min(end, expanded_end) - max(start, expanded_start) > 1e-9:
                return True
    return False
