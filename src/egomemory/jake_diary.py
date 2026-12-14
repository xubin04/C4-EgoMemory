"""Optional precomputed upstream-style diary for 7-day EgoLifeQA."""

from concurrent.futures import ThreadPoolExecutor
from itertools import groupby

from .egolifeqa import seconds, stamp
from .official_egorag import Calls, digest


def buckets(rows, width):
    """Use the first observed minute as the anchor. Never span two dates."""
    for _, group in groupby(rows, key=lambda x: x["day"]):
        batch = []
        end = 0
        for row in group:
            if batch and row["start"] >= end:
                yield batch
                batch = []
            if not batch:
                end = row["start"] // 60 * 60 + width
            batch.append(row)
        if batch:
            yield batch


def summarize(clips, docs, events, api, model, workers):
    inputs = [
        {"day": c["day"], "start": c["start"], "end": c["end"], "text": doc}
        for c, doc in zip(clips, docs)
        if doc
    ]
    data = {
        "fingerprint": digest(docs),
        "ids": digest([c["id"] for c in clips]),
        "model": model,
    }
    levels = [
        ("minutes", 600, events.system_message_min, ""),
        (
            "hours",
            3600,
            events.system_message_hour,
            ". Strictly output below 500 words in total.",
        ),
        (
            "days",
            86400,
            events.system_message_day,
            ". The output should be around 1500 words in total.",
        ),
    ]
    with ThreadPoolExecutor(workers) as pool:
        for level, width, system, suffix in levels:

            def generate(group, level=level, system=system, suffix=suffix):
                calls = Calls(api, model)
                calls.stage = "diary"
                text = [r["text"] for r in group]
                context = str(text) if level == "minutes" else "\n".join(text)
                result = calls(
                    f"All descriptions: {context}{suffix}",
                    system_message=system,
                    max_tokens=3072 if level == "days" else 1800,
                )
                return {
                    "day": group[0]["day"],
                    "start": group[0]["start"],
                    "end": max(r["end"] for r in group),
                    "text": result,
                    "usage": calls.log,
                }

            inputs = list(pool.map(generate, buckets(inputs, width)))
            data[level] = inputs
            print(level, len(inputs), flush=True)
    return data


def causal_documents(q, valid, clips, docs, diary):
    """Older days, completed hours, and the current incomplete hour only."""
    cutoff = (q.day, seconds(q.time))

    def record(row):
        return {
            "date": row["day"],
            "start_time": int(stamp(row["start"])),
            "end_time": int(stamp(row["end"])),
            "generated_text": row["text"],
        }

    days = [record(d) for d in diary["days"] if d["day"] < q.day]
    complete = [h for h in diary["hours"] if (h["day"], h["end"]) <= cutoff]
    hours = [record(h) for h in complete]
    last = max((h["end"] for h in complete if h["day"] == q.day), default=0)
    partial = [
        r
        for r in diary["minutes"]
        if r["day"] == q.day and last < r["end"] <= cutoff[1]
    ]
    prefix = partial[-1]["end"] if partial else last
    remaining = [
        i
        for i in valid
        if clips[i]["day"] == q.day and prefix < clips[i]["end"] <= cutoff[1]
    ]
    # Input containing an incomplete clip must never pass through here even if
    # the caller accidentally gives us an unfiltered list.
    parts = [r["text"] for r in partial] + [docs[i] for i in remaining]
    if parts:
        first = partial[0]["start"] if partial else clips[remaining[0]]["start"]
        hours.append(
            {
                "date": q.day,
                "start_time": int(stamp(first)),
                "end_time": int(q.time),
                "generated_text": "\n".join(parts),
            }
        )
    elif hours and hours[-1]["date"] == q.day:
        hours[-1]["end_time"] = int(q.time)
    else:
        hours.append(
            {
                "date": q.day,
                "start_time": int(q.time),
                "end_time": int(q.time),
                "generated_text": "",
            }
        )
    return hours, days


def validate(diary, clips, docs):
    if diary["fingerprint"] != digest(docs) or diary["ids"] != digest(
        [c["id"] for c in clips]
    ):
        raise ValueError("Diary does not match this clip bank")
    rows = [c for c, doc in zip(clips, docs) if doc]
    for level, width in (("minutes", 600), ("hours", 3600), ("days", 86400)):
        expected = [
            (b[0]["day"], b[0]["start"], max(c["end"] for c in b))
            for b in buckets(rows, width)
        ]
        rows = diary[level]
        if [(r["day"], r["start"], r["end"]) for r in rows] != expected:
            raise ValueError("Diary does not match source intervals")
