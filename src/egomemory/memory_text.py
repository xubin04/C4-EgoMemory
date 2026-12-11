from __future__ import annotations

from typing import Any


def group_contiguous_records(
    records: list[dict[str, Any]], max_gap_seconds: float = 0.2
) -> list[dict[str, Any]]:
    """Merge sampled adjacent windows into retrieval episodes without altering raw memory."""
    groups: list[list[dict[str, Any]]] = []
    for record in sorted(records, key=lambda row: row["start_time"]):
        if groups and record["start_time"] - groups[-1][-1]["end_time"] <= max_gap_seconds:
            groups[-1].append(record)
        else:
            groups.append([record])
    episodes = []
    for index, members in enumerate(groups, start=1):
        episodes.append(
            {
                "observation_id": f"episode_{index:03d}",
                "video_id": members[0]["video_id"],
                "start_time": members[0]["start_time"],
                "end_time": members[-1]["end_time"],
                "members": members,
            }
        )
    return episodes


def _value_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        return " ".join(_value_text(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(_value_text(item) for item in value)
    return str(value)


def raw_caption_text(record: dict[str, Any]) -> str:
    return str(record.get("caption_context") or "")


def structured_memory_text(record: dict[str, Any], weighted: bool = True) -> str:
    observation = record.get("observation", {})
    scene = str(observation.get("scene_summary") or "")
    people = []
    for item in observation.get("people", []):
        people.append(" ".join([_value_text(item.get("name")), _value_text(item.get("description"))]))
    objects = []
    for item in observation.get("objects", []):
        text = " ".join(
            [
                _value_text(item.get("label")),
                _value_text(item.get("attributes")),
                _value_text(item.get("location")),
                _value_text(item.get("state")),
            ]
        )
        objects.append((text + " ") * (3 if weighted else 1))
    actions = []
    for item in observation.get("actions", []):
        text = " ".join(
            [
                _value_text(item.get("actor")),
                _value_text(item.get("action")),
                _value_text(item.get("object")),
                _value_text(item.get("from_location")),
                _value_text(item.get("to_location")),
            ]
        )
        actions.append((text + " ") * (3 if weighted else 1))
    audio = []
    for item in observation.get("audio_facts", []):
        audio.append(" ".join([_value_text(item.get("speaker")), _value_text(item.get("content"))]))
    visible_text = [_value_text(item) for item in observation.get("visible_text", [])]
    return " ".join([scene, *people, *objects, *actions, *audio, *visible_text])


def readable_evidence(record: dict[str, Any]) -> str:
    observation = record.get("observation", {})
    lines = [f"scene: {observation.get('scene_summary', '')}"]
    for item in observation.get("objects", []):
        lines.append(
            "object: "
            + " | ".join(
                str(item.get(field) or "")
                for field in ("label", "attributes", "location", "state")
            )
        )
    for item in observation.get("actions", []):
        lines.append(
            "action: "
            + " | ".join(
                str(item.get(field) or "")
                for field in ("actor", "action", "object", "from_location", "to_location")
            )
        )
    for item in observation.get("audio_facts", []):
        lines.append(f"audio: {item.get('speaker', 'unknown')}: {item.get('content', '')}")
    return "\n".join(lines)

