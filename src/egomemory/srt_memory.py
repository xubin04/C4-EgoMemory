from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re

from .time_utils import parse_clock


_SRT_CLOCK_RE = re.compile(r"_(\d{8})\.srt$", re.IGNORECASE)
_RANGE_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s+-->\s+"
    r"(\d{2}):(\d{2}):(\d{2}),(\d{3})"
)


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str
    source: str


@dataclass
class Observation:
    observation_id: str
    video_id: str
    start_time: float
    end_time: float
    text: str
    sources: list[str] = field(default_factory=list)


def _relative_seconds(parts: tuple[str, str, str, str]) -> float:
    hour, minute, second, millisecond = map(int, parts)
    return hour * 3600 + minute * 60 + second + millisecond / 1000


def parse_srt(path: str | Path, source: str) -> list[Cue]:
    path = Path(path)
    match = _SRT_CLOCK_RE.search(path.name)
    if not match:
        raise ValueError(f"SRT filename has no HHMMSScc suffix: {path.name}")
    base = parse_clock(match.group(1))
    raw = path.read_text(encoding="utf-8", errors="replace")
    cues: list[Cue] = []
    for block in re.split(r"\r?\n\s*\r?\n", raw.strip()):
        lines = block.splitlines()
        if len(lines) < 3:
            continue
        time_match = _RANGE_RE.fullmatch(lines[1].strip())
        if not time_match:
            continue
        parts = time_match.groups()
        cues.append(
            Cue(
                start=base + _relative_seconds(parts[:4]),
                end=base + _relative_seconds(parts[4:]),
                text=" ".join(line.strip() for line in lines[2:] if line.strip()),
                source=source,
            )
        )
    return cues


def parse_relative_srt(path: str | Path, source: str = "transcript") -> list[Cue]:
    """Parse an ordinary video-relative SRT whose clock starts at 00:00:00."""
    path = Path(path)
    raw = path.read_text(encoding="utf-8", errors="replace")
    cues: list[Cue] = []
    for block in re.split(r"\r?\n\s*\r?\n", raw.strip()):
        lines = block.splitlines()
        if len(lines) < 3:
            continue
        time_match = _RANGE_RE.fullmatch(lines[1].strip())
        if not time_match:
            continue
        parts = time_match.groups()
        cues.append(
            Cue(
                start=_relative_seconds(parts[:4]),
                end=_relative_seconds(parts[4:]),
                text=" ".join(line.strip() for line in lines[2:] if line.strip()),
                source=source,
            )
        )
    return cues


def load_egolife_cues(data_root: str | Path) -> list[Cue]:
    root = Path(data_root) / "EgoLifeCap"
    cues: list[Cue] = []
    for source, folder in (("dense_caption", "DenseCaption"), ("transcript", "Transcript")):
        for path in sorted((root / folder).rglob("*.srt")):
            cues.extend(parse_srt(path, source))
    return sorted(cues, key=lambda cue: (cue.start, cue.end, cue.source))


def build_observations(
    cues: list[Cue], video_id: str, window_seconds: float = 6.0
) -> list[Observation]:
    """Aggregate existing captions into timestamped proxy-memory windows."""
    if not cues:
        return []
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    first = int(min(cue.start for cue in cues) // window_seconds) * window_seconds
    last = max(cue.end for cue in cues)
    observations: list[Observation] = []
    cursor = first
    while cursor <= last:
        window_cues = [
            cue for cue in cues if cue.start < cursor + window_seconds and cue.end > cursor
        ]
        if window_cues:
            text = " ".join(cue.text for cue in window_cues)
            sources = sorted({cue.source for cue in window_cues})
            observations.append(
                Observation(
                    observation_id=f"{video_id}_{int(cursor * 100):08d}",
                    video_id=video_id,
                    start_time=cursor,
                    end_time=cursor + window_seconds,
                    text=text,
                    sources=sources,
                )
            )
        cursor += window_seconds
    return observations

