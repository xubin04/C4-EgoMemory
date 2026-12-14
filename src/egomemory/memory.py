"""Hierarchical memory schema, SRT alignment, association, builders, and Qwen summarizers."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Sequence

from .video import ClipManifestEntry, VideoTimeline, format_clock
from .vlm import CLIP_PROMPT_VERSION, VisionLanguageClient, parse_json_object

SUMMARY_PROMPT_VERSION = "egorag-summary-v1"

ALIASES: dict[str, str] = {
    "fridge": "refrigerator",
    "icebox": "refrigerator",
    "mug": "cup",
    "glass": "cup",
    "trash can": "trash bin",
    "garbage bin": "trash bin",
    "phone": "smartphone",
    "cellphone": "smartphone",
    "laptop": "computer",
}


def canonical_label(label: str) -> str:
    cleaned = " ".join(str(label or "").strip().lower().split())
    return ALIASES.get(cleaned, cleaned)


@dataclass(frozen=True)
class Cue:
    start_ms: int
    end_ms: int
    text: str
    kind: str = "transcript"
    translation: str = ""


@dataclass(frozen=True)
class Observation:
    start_time: float
    end_time: float
    summary: str
    entities: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    state_changes: list[str] = field(default_factory=list)
    location: str = ""
    date: str = "DAY1"
    video_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _ms_from_srt(token: str) -> int:
    hh, mm, ss, ms = re.split(r"[:,]", token.strip())
    return (int(hh) * 3600 + int(mm) * 60 + int(ss)) * 1000 + int(ms)


def parse_srt(path: Path, base_offset_sec: float = 0.0, kind: str = "transcript") -> list[Cue]:
    raw = Path(path).read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return []
    offset_ms = round(base_offset_sec * 1000)
    cues: list[Cue] = []
    for block in re.split(r"\r?\n\r?\n+", raw):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue
        t_idx = 1 if "-->" in lines[1] else 0
        if "-->" not in lines[t_idx]:
            continue
        left, right = [p.strip() for p in lines[t_idx].split("-->", 1)]
        text = " ".join(lines[t_idx + 1 :])
        cues.append(
            Cue(
                start_ms=_ms_from_srt(left) + offset_ms,
                end_ms=_ms_from_srt(right) + offset_ms,
                text=text,
                kind=kind,
            )
        )
    return cues


def parse_relative_srt(path: Path, kind: str = "transcript") -> list[Cue]:
    return parse_srt(path, base_offset_sec=0.0, kind=kind)


def load_egolife_cues(data_root: Path) -> list[Cue]:
    cues: list[Cue] = []
    root = Path(data_root)
    for srt in sorted(root.rglob("*.srt")):
        kind = "dense_caption" if "densecaption" in str(srt).lower() else "transcript"
        cues.extend(parse_srt(srt, kind=kind))
    cues.sort(key=lambda c: (c.start_ms, c.end_ms))
    return cues


def build_observations(cues: Sequence[Cue], window_seconds: float = 6.0) -> list[Observation]:
    if not cues:
        return []
    grouped: dict[int, list[Cue]] = defaultdict(list)
    for cue in cues:
        bucket = int((cue.start_ms / 1000.0) // window_seconds)
        grouped[bucket].append(cue)
    observations: list[Observation] = []
    for bucket in sorted(grouped):
        start = bucket * window_seconds
        end = start + window_seconds
        text = " ".join(c.text for c in grouped[bucket] if c.text.strip())
        observations.append(Observation(start_time=start, end_time=end, summary=text))
    return observations


def group_contiguous_records(records: Sequence[dict[str, Any]], gap_tolerance: float = 1.0) -> list[list[dict[str, Any]]]:
    if not records:
        return []
    ordered = sorted(records, key=lambda r: (float(r.get("start_time", 0.0)), float(r.get("end_time", 0.0))))
    groups: list[list[dict[str, Any]]] = [[ordered[0]]]
    for item in ordered[1:]:
        prev_end = float(groups[-1][-1].get("end_time", 0.0))
        cur_start = float(item.get("start_time", 0.0))
        if cur_start - prev_end <= gap_tolerance:
            groups[-1].append(item)
        else:
            groups.append([item])
    return groups


def raw_caption_text(record: dict[str, Any] | Any) -> str:
    if isinstance(record, dict):
        return str(record.get("visual_caption") or record.get("caption") or record.get("summary") or "").strip()
    return str(getattr(record, "visual_caption", "") or getattr(record, "summary", "")).strip()


def structured_memory_text(record: dict[str, Any] | Any) -> str:
    if isinstance(record, dict):
        items = record.get("structured_memory") or []
        if isinstance(items, str):
            return items.strip()
        parts = [str(x).strip() for x in items if str(x).strip()]
        entities = [str(x).strip() for x in record.get("entities", []) if str(x).strip()]
        events = [str(x).strip() for x in record.get("events", []) if str(x).strip()]
        changes = [str(x).strip() for x in record.get("state_changes", []) if str(x).strip()]
    else:
        parts = list(getattr(record, "structured_memory", ()) or ())
        entities = list(getattr(record, "entities", ()) or ())
        events = list(getattr(record, "events", ()) or ())
        changes = list(getattr(record, "state_changes", ()) or ())
    extra = []
    if entities:
        extra.append("Entities: " + ", ".join(entities))
    if events:
        extra.append("Events: " + ", ".join(events))
    if changes:
        extra.append("Changes: " + "; ".join(changes))
    return "\n".join([*parts, *extra]).strip()


def readable_evidence(record: dict[str, Any] | Any, max_chars: int = 400) -> str:
    raw = raw_caption_text(record)
    structured = structured_memory_text(record)
    combined = " | ".join(part for part in (raw, structured) if part)
    if len(combined) > max_chars:
        return combined[: max_chars - 3].rstrip() + "..."
    return combined


def associate_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    entity_ids: dict[str, str] = {}
    event_ids: dict[str, str] = {}
    linked: list[dict[str, Any]] = []
    for rec in records:
        row = dict(rec)
        resolved_entities: list[str] = []
        resolved_obj_ids: list[str] = []
        for raw_ent in row.get("entities", []):
            canon = canonical_label(raw_ent)
            if not canon:
                continue
            resolved_entities.append(canon)
            if canon not in entity_ids:
                entity_ids[canon] = f"obj_{len(entity_ids) + 1:03d}"
            resolved_obj_ids.append(entity_ids[canon])

        resolved_events: list[str] = []
        resolved_evt_ids: list[str] = []
        for raw_evt in row.get("events", []):
            canon_evt = " ".join(str(raw_evt).strip().lower().split())
            if not canon_evt:
                continue
            resolved_events.append(canon_evt)
            if canon_evt not in event_ids:
                event_ids[canon_evt] = f"evt_{len(event_ids) + 1:03d}"
            resolved_evt_ids.append(event_ids[canon_evt])

        row["entities"] = list(dict.fromkeys(resolved_entities))
        row["object_ids"] = list(dict.fromkeys(resolved_obj_ids))
        row["events"] = list(dict.fromkeys(resolved_events))
        row["event_ids"] = list(dict.fromkeys(resolved_evt_ids))
        linked.append(row)
    return linked


def day_number(value: str) -> int:
    match = re.search(r"DAY(\d+)", str(value or ""), re.IGNORECASE)
    return int(match.group(1)) if match else 1


def is_complete_before(
    clip_date: str,
    clip_end_time: float,
    query_date: str,
    query_time: float,
) -> bool:
    c_day = day_number(clip_date)
    q_day = day_number(query_date)
    if c_day < q_day:
        return True
    if c_day > q_day:
        return False
    return float(clip_end_time) <= float(query_time) + 1e-6


@dataclass(frozen=True)
class ClipMemory:
    clip_id: str
    video_id: str
    date: str
    source_path: str
    start_time: float
    end_time: float
    representative_timestamps: list[float] = field(default_factory=list)
    representative_frame_ids: list[str] = field(default_factory=list)
    visual_caption: str = ""
    transcript: str = ""
    structured_memory: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    object_ids: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)
    event_ids: list[str] = field(default_factory=list)
    state_changes: list[str] = field(default_factory=list)
    caption_source: str = "qwen3_vl"

    @property
    def combined_text(self) -> str:
        return " ".join(
            part
            for part in (
                self.visual_caption,
                self.transcript,
                " ".join(self.structured_memory),
                " ".join(self.entities),
                " ".join(self.events),
                " ".join(self.state_changes),
            )
            if part
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ClipMemory":
        return cls(
            clip_id=str(payload["clip_id"]),
            video_id=str(payload["video_id"]),
            date=str(payload.get("date", "DAY1")),
            source_path=str(payload.get("source_path", "")),
            start_time=float(payload["start_time"]),
            end_time=float(payload["end_time"]),
            representative_timestamps=[float(x) for x in payload.get("representative_timestamps", [])],
            representative_frame_ids=[str(x) for x in payload.get("representative_frame_ids", [])],
            visual_caption=str(payload.get("visual_caption", "")),
            transcript=str(payload.get("transcript", "")),
            structured_memory=[str(x) for x in payload.get("structured_memory", [])],
            entities=[str(x) for x in payload.get("entities", [])],
            object_ids=[str(x) for x in payload.get("object_ids", [])],
            events=[str(x) for x in payload.get("events", [])],
            event_ids=[str(x) for x in payload.get("event_ids", [])],
            state_changes=[str(x) for x in payload.get("state_changes", [])],
            caption_source=str(payload.get("caption_source", "qwen3_vl")),
        )


@dataclass(frozen=True)
class TemporalSummary:
    summary_id: str
    level: str
    video_id: str
    date: str
    start_time: float
    end_time: float
    summary: str
    clip_ids: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    events: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TemporalSummary":
        return cls(
            summary_id=str(payload["summary_id"]),
            level=str(payload["level"]),
            video_id=str(payload["video_id"]),
            date=str(payload.get("date", "DAY1")),
            start_time=float(payload["start_time"]),
            end_time=float(payload["end_time"]),
            summary=str(payload.get("summary", "")),
            clip_ids=[str(x) for x in payload.get("clip_ids", [])],
            entities=[str(x) for x in payload.get("entities", [])],
            events=[str(x) for x in payload.get("events", [])],
        )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(row, ensure_ascii=False) for row in records]
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


class HierarchicalMemoryBank:
    """Three-tier clip / hour / day memory bank enforcing strict query-time cutoffs."""

    def __init__(
        self,
        clips: Sequence[ClipMemory],
        hour_summaries: Sequence[TemporalSummary] = (),
        day_summaries: Sequence[TemporalSummary] = (),
    ) -> None:
        self.clips = sorted(clips, key=lambda c: (day_number(c.date), c.start_time))
        self.hour_summaries = sorted(hour_summaries, key=lambda s: (day_number(s.date), s.start_time))
        self.day_summaries = sorted(day_summaries, key=lambda s: (day_number(s.date), s.start_time))
        self.clips_by_id = {c.clip_id: c for c in self.clips}

    @classmethod
    def from_directory(cls, directory: Path) -> "HierarchicalMemoryBank":
        root = Path(directory)
        clips = [ClipMemory.from_dict(row) for row in read_jsonl(root / "clip_memory.jsonl")]
        hours = [TemporalSummary.from_dict(row) for row in read_jsonl(root / "hour_summaries.jsonl")]
        days = [TemporalSummary.from_dict(row) for row in read_jsonl(root / "day_summaries.jsonl")]
        return cls(clips, hours, days)

    def eligible_clips(self, video_id: str, query_date: str, query_time: float) -> list[ClipMemory]:
        return [
            clip
            for clip in self.clips
            if clip.video_id == video_id and is_complete_before(clip.date, clip.end_time, query_date, query_time)
        ]

    def eligible_hours(self, video_id: str, query_date: str, query_time: float) -> list[TemporalSummary]:
        return [
            summary
            for summary in self.hour_summaries
            if summary.video_id == video_id and is_complete_before(summary.date, summary.end_time, query_date, query_time)
        ]

    def eligible_days(self, video_id: str, query_date: str, query_time: float) -> list[TemporalSummary]:
        return [
            summary
            for summary in self.day_summaries
            if summary.video_id == video_id and is_complete_before(summary.date, summary.end_time, query_date, query_time)
        ]

    def eligible_summaries(self, video_id: str, level: str, query_date: str, query_time: float) -> list[TemporalSummary]:
        if level == "hour":
            return self.eligible_hours(video_id, query_date, query_time)
        if level == "day":
            return self.eligible_days(video_id, query_date, query_time)
        raise ValueError(f"Unknown summary level: {level!r}")


@dataclass(frozen=True)
class MemoryWindow:
    window_id: str
    start_time: float
    end_time: float
    sample_timestamps: list[float]


def windows_for_timeline(
    timeline: VideoTimeline,
    window_seconds: float = 6.0,
    samples_per_window: int = 3,
) -> list[MemoryWindow]:
    windows: list[MemoryWindow] = []
    idx = 0
    cursor = timeline.start
    while cursor < timeline.end - 1e-6:
        end = min(timeline.end, cursor + window_seconds)
        idx += 1
        pts = timeline.sample_uniform(cursor, end, samples_per_window)
        windows.append(MemoryWindow(f"win_{idx:04d}", round(cursor, 3), round(end, 3), pts))
        cursor = end
    return windows


def containing_window(windows: Sequence[MemoryWindow], timestamp: float) -> MemoryWindow | None:
    for win in windows:
        if win.start_time - 1e-6 <= timestamp <= win.end_time + 1e-6:
            return win
    return None


def aligned_cues(cues: Sequence[Cue], start_time: float, end_time: float) -> list[Cue]:
    start_ms = round(start_time * 1000)
    end_ms = round(end_time * 1000)
    return [c for c in cues if min(c.end_ms, end_ms) > max(c.start_ms, start_ms)]


def aligned_caption_context(cues: Sequence[Cue], start_time: float, end_time: float) -> str:
    matched = aligned_cues(cues, start_time, end_time)
    return " ".join(c.text.strip() for c in matched if c.text.strip())


def normalize_observation(payload: dict[str, Any], start_time: float, end_time: float) -> Observation:
    entities = [canonical_label(e) for e in payload.get("entities", []) if str(e).strip()]
    events = [str(e).strip() for e in payload.get("events", []) if str(e).strip()]
    changes = [str(c).strip() for c in payload.get("state_changes", []) if str(c).strip()]
    return Observation(
        start_time=float(start_time),
        end_time=float(end_time),
        summary=str(payload.get("summary") or payload.get("caption") or "").strip(),
        entities=list(dict.fromkeys(entities)),
        events=events,
        state_changes=changes,
        location=str(payload.get("location", "")).strip(),
    )


class MemoryBuilder:
    """Windowed VLM memory extractor over a VideoTimeline."""

    def __init__(self, timeline: VideoTimeline, client: VisionLanguageClient, cues: Sequence[Cue] = ()) -> None:
        self.timeline = timeline
        self.client = client
        self.cues = list(cues)

    def build_window(self, window: MemoryWindow) -> Observation:
        frames = [(ts, self.timeline.read_frame(ts)) for ts in window.sample_timestamps]
        result = self.client.extract(frames, window.start_time, window.end_time)
        return normalize_observation(result.payload, window.start_time, window.end_time)


def load_structured_records(path: Path | None) -> list[dict[str, Any]]:
    if path is None or not Path(path).exists():
        return []
    return read_jsonl(Path(path))


def build_clip_memory_records(
    manifest: Sequence[ClipManifestEntry],
    cues: Sequence[Cue] = (),
    structured_records: Sequence[dict[str, Any]] = (),
) -> list[ClipMemory]:
    linked_structured = associate_records(structured_records)
    records: list[ClipMemory] = []
    for entry in manifest:
        overlap_cues = aligned_cues(cues, entry.start_time, entry.end_time)
        transcript = " ".join(c.text for c in overlap_cues if c.kind == "transcript" and c.text.strip())
        dense_proxy = " ".join(c.text for c in overlap_cues if c.kind != "transcript" and c.text.strip())
        matched_struct = [
            rec
            for rec in linked_structured
            if min(float(rec.get("end_time", 0.0)), entry.end_time)
            > max(float(rec.get("start_time", 0.0)), entry.start_time)
        ]
        struct_lines = [str(r.get("summary", "")).strip() for r in matched_struct if str(r.get("summary", "")).strip()]
        entities = sorted({e for r in matched_struct for e in r.get("entities", [])})
        obj_ids = sorted({oid for r in matched_struct for oid in r.get("object_ids", [])})
        events = sorted({e for r in matched_struct for e in r.get("events", [])})
        evt_ids = sorted({eid for r in matched_struct for eid in r.get("event_ids", [])})
        changes = [c for r in matched_struct for c in r.get("state_changes", [])]
        caption = dense_proxy or (" ".join(struct_lines) if struct_lines else transcript)
        source = "dataset_action_narration_proxy" if (dense_proxy and not matched_struct) else "structured_proxy"
        records.append(
            ClipMemory(
                clip_id=entry.clip_id,
                video_id=entry.video_id,
                date=entry.date,
                source_path=entry.source_path,
                start_time=entry.start_time,
                end_time=entry.end_time,
                representative_timestamps=list(entry.representative_timestamps),
                representative_frame_ids=list(entry.representative_frame_ids),
                visual_caption=caption,
                transcript=transcript,
                structured_memory=struct_lines,
                entities=entities,
                object_ids=obj_ids,
                events=events,
                event_ids=evt_ids,
                state_changes=changes,
                caption_source=source,
            )
        )
    return records


def build_extractively_summarized_hierarchy(
    clips: Sequence[ClipMemory],
) -> tuple[list[TemporalSummary], list[TemporalSummary]]:
    by_hour: dict[tuple[str, str, int], list[ClipMemory]] = defaultdict(list)
    by_day: dict[tuple[str, str], list[ClipMemory]] = defaultdict(list)
    for clip in clips:
        hour_bucket = int(clip.start_time // 3600)
        by_hour[(clip.video_id, clip.date, hour_bucket)].append(clip)
        by_day[(clip.video_id, clip.date)].append(clip)

    hour_summaries: list[TemporalSummary] = []
    for (video_id, date, hour_idx), group in sorted(by_hour.items()):
        text = " ".join(c.visual_caption or c.transcript for c in group if (c.visual_caption or c.transcript))[:1200]
        hour_summaries.append(
            TemporalSummary(
                summary_id=f"{video_id}_{date}_hour_{hour_idx:02d}",
                level="hour",
                video_id=video_id,
                date=date,
                start_time=min(c.start_time for c in group),
                end_time=max(c.end_time for c in group),
                summary=text,
                clip_ids=[c.clip_id for c in group],
                entities=sorted({e for c in group for e in c.entities}),
                events=sorted({e for c in group for e in c.events}),
            )
        )

    day_summaries: list[TemporalSummary] = []
    for (video_id, date), group in sorted(by_day.items()):
        text = " ".join(c.visual_caption or c.transcript for c in group if (c.visual_caption or c.transcript))[:1500]
        day_summaries.append(
            TemporalSummary(
                summary_id=f"{video_id}_{date}_day",
                level="day",
                video_id=video_id,
                date=date,
                start_time=min(c.start_time for c in group),
                end_time=max(c.end_time for c in group),
                summary=text,
                clip_ids=[c.clip_id for c in group],
                entities=sorted({e for c in group for e in c.entities}),
                events=sorted({e for c in group for e in c.events}),
            )
        )
    return hour_summaries, day_summaries


def write_memory_bank(
    output_dir: Path,
    clips: Sequence[ClipMemory],
    hour_summaries: Sequence[TemporalSummary],
    day_summaries: Sequence[TemporalSummary],
) -> None:
    root = Path(output_dir)
    write_jsonl(root / "clip_memory.jsonl", [c.to_dict() for c in clips])
    write_jsonl(root / "hour_summaries.jsonl", [s.to_dict() for s in hour_summaries])
    write_jsonl(root / "day_summaries.jsonl", [s.to_dict() for s in day_summaries])


class EgoGPTStyleClipCaptionBuilder:
    """Cached per-clip VLM captioner aligning representative frames and transcript cues."""

    def __init__(
        self,
        timeline: VideoTimeline,
        cues: Sequence[Cue],
        client: VisionLanguageClient,
        cache_dir: Path,
    ) -> None:
        self.timeline = timeline
        self.cues = list(cues)
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def build(self, entry: ClipManifestEntry, retry_errors: bool = True) -> dict[str, Any]:
        cues_text = aligned_caption_context(self.cues, entry.start_time, entry.end_time)
        key_raw = json.dumps(
            {
                "v": CLIP_PROMPT_VERSION,
                "model": self.client.model,
                "clip_id": entry.clip_id,
                "times": entry.representative_timestamps,
                "cues": cues_text,
            },
            sort_keys=True,
        )
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:20]
        cache_path = self.cache_dir / f"{entry.clip_id}_{key}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("status") == "ok" or not retry_errors:
                cached["cache_hit"] = True
                return cached

        try:
            frames = [(ts, self.timeline.read_frame(ts)) for ts in entry.representative_timestamps]
            res = self.client.caption_clip(frames, entry.start_time, entry.end_time, cues_text=cues_text)
            record = {
                "clip_id": entry.clip_id,
                "status": "ok",
                "cache_hit": False,
                "payload": res.payload,
                "input_tokens": res.input_tokens,
                "output_tokens": res.output_tokens,
                "latency_ms": res.latency_ms,
            }
        except Exception as exc:
            record = {
                "clip_id": entry.clip_id,
                "status": "error",
                "cache_hit": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        cache_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        return record


def overlay_qwen_captions(
    base_clips: Sequence[ClipMemory],
    caption_results: Sequence[dict[str, Any]],
) -> list[ClipMemory]:
    by_id = {r["clip_id"]: r for r in caption_results if r.get("status") == "ok"}
    updated: list[ClipMemory] = []
    for clip in base_clips:
        res = by_id.get(clip.clip_id)
        if res is None:
            updated.append(clip)
            continue
        payload = res.get("payload", {})
        entities = sorted({canonical_label(e) for e in payload.get("entities", []) if str(e).strip()} | set(clip.entities))
        events = sorted({str(e).strip() for e in payload.get("events", []) if str(e).strip()} | set(clip.events))
        changes = [str(c).strip() for c in payload.get("state_changes", []) if str(c).strip()] or list(clip.state_changes)
        struct = [str(s).strip() for s in payload.get("structured_memory", []) if str(s).strip()] or list(clip.structured_memory)
        caption_text = str(payload.get("caption") or clip.visual_caption).strip()
        updated.append(
            ClipMemory(
                clip_id=clip.clip_id,
                video_id=clip.video_id,
                date=clip.date,
                source_path=clip.source_path,
                start_time=clip.start_time,
                end_time=clip.end_time,
                representative_timestamps=clip.representative_timestamps,
                representative_frame_ids=clip.representative_frame_ids,
                visual_caption=caption_text,
                transcript=clip.transcript,
                structured_memory=struct,
                entities=entities,
                object_ids=clip.object_ids,
                events=events,
                event_ids=clip.event_ids,
                state_changes=changes,
                caption_source="qwen3_vl",
            )
        )
    return updated


class QwenHierarchySummarizer:
    """Cached hourly and daily summarizer over ClipMemory records."""

    def __init__(self, client: VisionLanguageClient, cache_dir: Path) -> None:
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def summarize(self, summary: TemporalSummary, source_texts: Sequence[str]) -> tuple[TemporalSummary, dict[str, Any]]:
        body = "\n".join(t for t in source_texts if t.strip())
        key_raw = json.dumps(
            {
                "v": SUMMARY_PROMPT_VERSION,
                "model": self.client.model,
                "summary_id": summary.summary_id,
                "body": body,
            },
            sort_keys=True,
        )
        key = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:20]
        cache_path = self.cache_dir / f"{summary.summary_id}_{key}.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            updated = TemporalSummary(
                summary_id=summary.summary_id,
                level=summary.level,
                video_id=summary.video_id,
                date=summary.date,
                start_time=summary.start_time,
                end_time=summary.end_time,
                summary=str(data.get("summary", summary.summary)),
                clip_ids=summary.clip_ids,
                entities=summary.entities,
                events=summary.events,
            )
            return updated, {**data, "cache_hit": True}

        prompt = (
            f"Summarize these chronological {summary.level}-level egocentric observations concisely "
            f"preserving key actions, objects, and transitions:\n{body}"
        )
        raw, in_tok, out_tok, latency_ms = self.client._complete_messages(
            [{"role": "user", "content": prompt}], max_tokens=500
        )
        parsed = parse_json_object(raw)
        summary_text = str(parsed.get("summary") or raw).strip()
        meta = {
            "summary_id": summary.summary_id,
            "summary": summary_text,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "latency_ms": latency_ms,
            "cache_hit": False,
        }
        cache_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        updated = TemporalSummary(
            summary_id=summary.summary_id,
            level=summary.level,
            video_id=summary.video_id,
            date=summary.date,
            start_time=summary.start_time,
            end_time=summary.end_time,
            summary=summary_text,
            clip_ids=summary.clip_ids,
            entities=summary.entities,
            events=summary.events,
        )
        return updated, meta


def qwen_summarize_hierarchy(
    clips: Sequence[ClipMemory],
    hour_summaries: Sequence[TemporalSummary],
    day_summaries: Sequence[TemporalSummary],
    summarizer: QwenHierarchySummarizer,
) -> tuple[list[TemporalSummary], list[TemporalSummary], list[dict[str, Any]]]:
    by_id = {c.clip_id: c for c in clips}
    results: list[dict[str, Any]] = []
    new_hours: list[TemporalSummary] = []
    for hour in hour_summaries:
        texts = [by_id[cid].combined_text for cid in hour.clip_ids if cid in by_id]
        updated, meta = summarizer.summarize(hour, texts)
        new_hours.append(updated)
        results.append(meta)

    new_days: list[TemporalSummary] = []
    for day in day_summaries:
        texts = [h.summary for h in new_hours if h.video_id == day.video_id and h.date == day.date]
        updated, meta = summarizer.summarize(day, texts)
        new_days.append(updated)
        results.append(meta)
    return new_hours, new_days, results
