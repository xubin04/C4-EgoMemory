"""Offline scoring; no VLM calls, no test split."""
from pilot_visual_review import Path, argparse, inputs, json, save
import csv
import hashlib
from egomemory.visual_review import guarded_followup


def write_rows(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def evaluate(archive, dev_root, directory, output):
    assert (directory / "archive.sha256").read_text() == hashlib.sha256(archive.read_bytes()).hexdigest()
    output.mkdir(parents=True,exist_ok=True)
    dialogs, counts = [], []
    for kind, q, private in inputs(archive,dev_root):
        def get(stage):
            obj = json.loads((directory / stage / (q.question_id + ".json")).read_text("utf8"))
            if "times" in obj:
                assert all(0 <= t <= q.query_time for t in obj["times"])
            return obj
        gold = "ABCD"[q.choices.index(private["answer"])]
        base = get("direct")
        common = dict(id=q.question_id, video=q.video_path.name, time=q.query_time,
                      question=q.question, gold=gold, direct=base["answer"])
        if kind == "dialog":
            ask = get("router")["ask"]
            proposed = guarded_followup(q.question,ask)
            answer = get("reply")
            final = get("resolved") if proposed else base
            changed = get("rewrite") if proposed else {}
            dialogs.append(dict(**common, ambiguous=private["is_ambiguous"],
                                proposed=ask, auto_original=answer["answer"] if ask else base["answer"],
                                guarded=proposed, reply=private["clarification_reply"],
                                appended=answer["answer"], generated=changed.get("question",""),
                                intent_ok=changed.get("intent_ok",""), final=final["answer"],
                                final_reason=final["reason"], references=final["evidence_ids"]))
        else:
            loc = get("review_localize")
            recent = get("review_recent45")
            comp = get("compact")
            last = get("recent_mcq")
            full_units, recent_units = get("units_full"), get("units_recent")
            counts.append(dict(**common, units_full=full_units["answer"], units_recent=recent_units["answer"],
                               units_full_reason=full_units["result"].get("reason"),
                               units_recent_reason=recent_units["result"].get("reason"), gold_text=private["answer"], target=private["temporal_windows"],
                               proposed=loc["bounds"], ledger=loc["count"], recent_events=recent["count"],
                               invalid_refs=recent.get("invalid_refs",False), compact=comp["result"]["estimate"],
                               compact_frames=comp["result"]["frames"], compact_reason=comp["result"]["reason"],
                               recent_mcq=last["answer"], recent_reason=last["reason"],direct_reason=base["reason"]))
    write_rows(output / "clarification.csv",dialogs)
    write_rows(output / "counting.csv",counts)
    summary = {}
    for flag in (True, False):
        group = [x for x in dialogs if x["ambiguous"]==flag]
        summary["ambiguous" if flag else "explicit"] = {
            "total": len(group),
            **{k:sum(x[k]==x["gold"] for x in group) for k in ("direct","appended","auto_original","final")},
            **{k+"_asked":sum(bool(x[k]) for x in group) for k in ("proposed","guarded")}
        }
    summary["count"] = dict(total=len(counts), **{
        k:sum(x[k]==x["gold"] for x in counts) for k in ("direct","recent_mcq","units_full","units_recent")})
    # Share only aggregate counters. The other CSVs contain private model text.
    methods = [
        ("guess", "direct", lambda r: False),
        ("always_append", "appended", lambda r: True),
        ("ask_if_proposed", "auto_original", lambda r: bool(r["proposed"])),
        ("guarded_rewrite", "final", lambda r: bool(r["guarded"])),
    ]
    aggregates = []
    for name, field, asked in methods:
        aggregates.append(dict(
            method=name, n=len(dialogs),
            correct=sum(r[field] == r["gold"] for r in dialogs),
            asked=sum(asked(r) for r in dialogs),
            asked_clear=sum(asked(r) and not r["ambiguous"] for r in dialogs),
            ambiguous_correct=sum(r[field] == r["gold"] and r["ambiguous"] for r in dialogs),
        ))
    write_rows(output / "dialog_summary.csv", aggregates)
    save(output/"pilot_scores.json",summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("archive","dev_root","directory","output"):
        p.add_argument(name, type=Path)
    evaluate(**vars(p.parse_args()))
