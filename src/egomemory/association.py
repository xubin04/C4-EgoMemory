from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import re
from typing import Any


ALIASES = {
    "mobile phone": "phone",
    "smartphone": "phone",
    "手机": "phone",
    "cell phone": "phone",
    "白板": "whiteboard",
    "white board": "whiteboard",
    "花": "flower",
    "花束": "flower",
    "鲜花": "flower",
    "桌子": "table",
    "餐桌": "table",
    "螺丝刀": "screwdriver",
    "马克笔": "marker",
    "记号笔": "marker",
    "拍板": "clapperboard",
    "场记板": "clapperboard",
}


def canonical_label(value: Any) -> str:
    label = re.sub(r"\s+", " ", str(value or "unknown").strip().lower())
    return ALIASES.get(label, label)


def _attribute_signature(item: dict[str, Any]) -> set[str]:
    attributes = item.get("attributes")
    if not isinstance(attributes, dict):
        return set()
    values: set[str] = set()
    for value in attributes.values():
        if isinstance(value, list):
            values.update(canonical_label(part) for part in value if part)
        elif value:
            values.add(canonical_label(value))
    return values


def associate_records(records: list[dict[str, Any]], max_gap_seconds: float = 18.0):
    """Conservatively link objects/events while preserving every raw observation."""
    output = deepcopy(sorted(records, key=lambda row: row["start_time"]))
    tracks: dict[str, list[dict[str, Any]]] = defaultdict(list)
    object_counter = 0
    event_counter = 0
    active_events: dict[tuple[str, str, str], dict[str, Any]] = {}
    for record in output:
        observation = record.get("observation", {})
        local_to_global: dict[str, str] = {}
        same_label_counts: defaultdict[str, int] = defaultdict(int)
        for item in observation.get("objects", []):
            same_label_counts[canonical_label(item.get("label"))] += 1
        used_tracks: set[str] = set()
        for item in observation.get("objects", []):
            label = canonical_label(item.get("label"))
            attributes = _attribute_signature(item)
            candidates = []
            if same_label_counts[label] == 1:
                for track in tracks[label]:
                    gap = record["start_time"] - track["last_seen"]
                    if 0 <= gap <= max_gap_seconds and track["object_id"] not in used_tracks:
                        conflict = bool(attributes and track["attributes"] and not (attributes & track["attributes"]))
                        if not conflict:
                            candidates.append(track)
            if len(candidates) == 1:
                track = candidates[0]
                possible_same_as = None
            else:
                object_counter += 1
                possible_same_as = candidates[0]["object_id"] if candidates else None
                track = {
                    "object_id": f"obj_{object_counter:04d}",
                    "label": label,
                    "attributes": set(attributes),
                    "last_seen": record["end_time"],
                }
                tracks[label].append(track)
            track["last_seen"] = record["end_time"]
            track["attributes"].update(attributes)
            item["object_id"] = track["object_id"]
            if possible_same_as:
                item["possible_same_as"] = possible_same_as
            used_tracks.add(track["object_id"])
            local_to_global[str(item.get("local_object_id") or "")] = track["object_id"]
        for action in observation.get("actions", []):
            object_value = str(action.get("object") or "")
            object_id = local_to_global.get(object_value, canonical_label(object_value))
            signature = (
                canonical_label(action.get("actor")),
                canonical_label(action.get("action")),
                object_id,
            )
            previous = active_events.get(signature)
            if previous and record["start_time"] - previous["last_seen"] <= max_gap_seconds:
                event_id = previous["event_id"]
            else:
                event_counter += 1
                event_id = f"evt_{event_counter:04d}"
            active_events[signature] = {"event_id": event_id, "last_seen": record["end_time"]}
            action["event_id"] = event_id
            if object_value:
                action["object_id"] = object_id
    return output

