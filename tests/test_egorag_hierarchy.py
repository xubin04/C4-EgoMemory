from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from egomemory.egorag import HierarchicalEgoRAG
from egomemory.memory_bank import ClipMemory, HierarchicalMemoryBank, TemporalSummary


def clip(clip_id, date, hour, start, text, event_ids=None):
    return ClipMemory(
        clip_id=clip_id,
        video_id="v",
        date=date,
        hour=hour,
        start_time=start,
        end_time=start + 30,
        video_path=f"{clip_id}.mp4",
        representative_frame_timestamps=[start + 15],
        evidence_frames=[{"frame_id": "f0", "timestamp": start + 15}],
        visual_caption=text,
        transcript=f"original {text}",
        event_ids=event_ids or [],
    )


def summary(summary_id, level, date, hour, start, end, text, children):
    return TemporalSummary(
        summary_id=summary_id,
        level=level,
        video_id="v",
        date=date,
        hour=hour,
        start_time=start,
        end_time=end,
        summary=text,
        child_ids=children,
    )


def make_memory():
    clips = [
        clip("d1h9", "DAY1", 9, 9 * 3600, "breakfast coffee"),
        clip("d1h10", "DAY1", 10, 10 * 3600, "silver screwdriver used by Alice", ["e1"]),
        clip("d1future", "DAY1", 10, 10 * 3600 + 600, "screwdriver future", ["e2"]),
        clip("d2", "DAY2", 9, 9 * 3600, "shopping flowers"),
    ]
    hours = [
        summary("h9", "hour", "DAY1", 9, 9 * 3600, 9 * 3600 + 30, "breakfast", ["d1h9"]),
        summary(
            "h10",
            "hour",
            "DAY1",
            10,
            10 * 3600,
            10 * 3600 + 630,
            "tools screwdriver",
            ["d1h10", "d1future"],
        ),
        summary("d2h9", "hour", "DAY2", 9, 9 * 3600, 9 * 3600 + 30, "shopping", ["d2"]),
    ]
    days = [
        summary("day1", "day", "DAY1", None, 9 * 3600, 10 * 3600 + 630, "tools and breakfast", ["h9", "h10"]),
        summary("day2", "day", "DAY2", None, 9 * 3600, 9 * 3600 + 30, "shopping", ["d2h9"]),
    ]
    return HierarchicalMemoryBank(clips, hours, days)


def test_hierarchy_selects_day_hour_then_clip_and_preserves_transcript():
    result = HierarchicalEgoRAG(make_memory(), top_hours=1).retrieve(
        "Who used the screwdriver?", 10 * 3600 + 500, "v", query_date="DAY1"
    )
    assert result.bundle.day_hits[0].date == "DAY1"
    assert result.bundle.hour_hits[0].hour == 10
    assert result.clip_hits[0].clip.clip_id == "d1h10"
    assert "original" in result.bundle.clips[0].transcript


def test_hierarchy_never_uses_future_clip_or_future_summary_content():
    cutoff = 10 * 3600 + 500
    result = HierarchicalEgoRAG(make_memory(), top_hours=1).retrieve(
        "screwdriver", cutoff, "v", query_date="DAY1"
    )
    assert all(hit.clip.end_time <= cutoff for hit in result.clip_hits)
    assert "d1future" not in [hit.clip.clip_id for hit in result.clip_hits]
    assert result.bundle.trace["query_safe_partial_summaries"] is True


def test_prior_day_with_later_clock_is_valid_for_next_day_query():
    result = HierarchicalEgoRAG(make_memory(), top_hours=1).retrieve(
        "screwdriver", 9 * 3600 + 60, "v", query_date="DAY2"
    )
    assert result.clip_hits[0].clip.date == "DAY1"
    assert result.clip_hits[0].clip.end_time > 9 * 3600 + 60

