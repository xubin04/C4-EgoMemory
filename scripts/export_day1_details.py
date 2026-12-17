"""Export only the DAY1 pilot's question text, choices and timed object changes."""

import argparse
import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"


def json_lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def seconds(clock):
    t = clock["time"]
    return int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:]) / 100


def describe(change, side):
    return " · ".join(filter(None, [change[side + "_state"], change[side + "_location"]]))


def export(qa, memory, linked):
    data = json.loads((DOCS / "demo_data.js").read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))
    questions = {str(q["ID"]): q for q in json.loads(qa.read_text(encoding="utf-8"))
                 if q["query_time"]["date"] == "DAY1"}
    prompts = {}
    for p in data["predictions"]:
        q = questions[p["qid"]]
        if seconds(q["query_time"]) != p["qtime"] or q["answer"] != p["gold"]:
            raise ValueError(f"Pilot question mismatch at {p['qid']}")
        prompts[p["qid"]] = {"question": q["question"], "choices": [q["choice_" + l] for l in "abcd"]}

    observations = {o["observation_id"]: o for o in json_lines(linked)}
    clips = {c["clip_id"]: c for c in json_lines(memory)}
    events = {}
    for c in data["clips"]:
        key = c["id"]
        clip = clips[key]
        if (clip["start_time"], clip["end_time"], clip["visual_caption"]) != (c["start"], c["end"], c["caption"]):
            raise ValueError(f"Pilot clip mismatch at {key}")
        for change in clip["state_changes"]:
            # A source observation can finish slightly after the parent clip.
            (source, obj), = [
                (o, obj) for oid in clip["source_observation_ids"]
                if (o := observations[oid])["start_time"] == change["timestamp"]
                for obj in o["observation"]["objects"] if obj["object_id"] == change["object_id"]
            ]
            if obj["state"] != change["to_state"] or not c["start"] <= source["start_time"] < c["end"]:
                raise ValueError(f"Unmatched state change at {key}")
            events.setdefault(key, []).append({
                "obj": obj["label"], "before": describe(change, "from"), "after": describe(change, "to"),
                "observed_until": source["end_time"],
            })
    return {"questions": prompts, "events": events}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qa", type=Path, help="EgoLifeQA_A1_JAKE.json")
    parser.add_argument("memory", type=Path, help="Pilot clip_memory.jsonl")
    parser.add_argument("linked", type=Path, help="Pilot memory_linked.jsonl")
    args = parser.parse_args()
    details = export(args.qa, args.memory, args.linked)
    output = "window.DAY1_DETAILS = " + json.dumps(details, ensure_ascii=False, indent=2) + ";\n"
    (DOCS / "day1_details.js").write_text(output, encoding="utf-8")
