"""Optional visual-only review. This module has no access to private QA annotations."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

from .qaego4d import PublicGroundVQAQuestion
from .vlm_client import VisionLanguageClient, _data_url, _retry_delay, _retryable, parse_json_object


def needs_count(question):
    return bool(re.search(r"\b(how many|how often|number of|count the)\b", question, re.I))


def select_interval(start, end, cutoff, limit=55, padding=3):
    """Pad a proposed activity, retain continuity across native 30 s boundaries."""
    if not all(map(math.isfinite, (start, end, cutoff))) or not 0 <= start < end <= cutoff:
        raise ValueError("Invalid activity proposal")
    lo, hi = max(0, start - padding), min(cutoff, end + padding)
    if hi - lo > limit:
        mid = (start + end) / 2
        lo = min(max(0, mid - limit / 2), cutoff - limit)
        hi = lo + limit
    return lo, hi


def parse_followup(value):
    question = str(value.get("followup") or "").strip()
    ask = value.get("ask")
    if not isinstance(ask, bool) or (ask and not question):
        raise ValueError("Missing routing decision or follow-up")
    return question if ask else ""


class VisualReview:
    def __init__(self, timeline, cache_dir, model="Qwen/Qwen3-VL-8B-Instruct"):
        self.timeline = timeline
        self.cache = Path(cache_dir)
        self.cache.mkdir(exist_ok=True, parents=True)
        self.client = VisionLanguageClient(provider="siliconflow", model=model)

    def inspect(self, q: PublicGroundVQAQuestion, task, times, side=448, limit=450):
        if not times or not all(0 <= t <= q.query_time <= self.timeline.end + 1e-3 for t in times):
            raise ValueError("Unsafe evidence time")
        if len(self.timeline.clips) != 1 or self.timeline.clips[0].path.resolve() != q.video_path.resolve():
            raise ValueError("Wrong source")
        prompt = f"{task}\nUser question: {q.question}\nTime now: {q.query_time:.3f} seconds."
        stat = q.video_path.stat()
        key = [str(q.video_path), stat.st_size, stat.st_mtime_ns, self.client.model, prompt, times, side, limit]
        path = self.cache / (hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".json")
        if path.exists():
            return json.loads(path.read_text(encoding="utf8"))
        content = [{"type": "text", "text": prompt}]
        for i, t in enumerate(times):
            img = _data_url(self.timeline.read_frame(t), max_side=side)
            content.extend([{"type": "text", "text": f"F{i} at {t:.3f}s"},
                            {"type": "image_url", "image_url": {"url": img}}])
        for attempt in range(3):
            try:
                response = self.client.client.chat.completions.create(
                    model=self.client.model, temperature=0, max_tokens=limit,
                    messages=[{"role": "user", "content": content}])
                result = parse_json_object(response.choices[0].message.content or "")
                payload = {"result": result, "times": times, "tokens": response.usage.total_tokens}
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf8")
                tmp.replace(path)
                return payload
            except Exception as error:
                if attempt == 2 or not _retryable(error):
                    raise
                time.sleep(_retry_delay(error, attempt))

    def clarify(self, q):
        decision = self.inspect(q, """Decide if clarification is needed BEFORE answering.
Look for competing plausible referents, repeated episodes, or a whole versus a part with different
attributes. Ask only when the user's wording leaves a real choice between interpretations.
An explicit distinguishing action, property, time or scope usually resolves it.
Lack of visibility alone is not ambiguity. Do not answer, guess the user's intention, or
reveal the requested attribute in a follow-up. Ask a single neutral question about the
distinguishing context if needed. Return JSON only:
{"ask":true or false,"reason":"short visual grounds","followup":"one question or empty"}""",
                                self.timeline.sample_uniform(q.query_time, 24))
        return parse_followup(decision["result"]), decision

    def locate_count(self, q):
        result = self.inspect(q, """Locate the activity needed to count. Identify one continuous episode
covering the first through last relevant action. Do not count yet. Distinguish manipulating
the requested objects from merely seeing them. Use the visible frame times, in seconds.
Return only JSON {"start":number,"end":number,"unit":"what counts as one","reason":"brief"}.""",
                              self.timeline.sample_uniform(q.query_time, 56))
        proposal = result["result"]
        bounds = select_interval(float(proposal["start"]), float(proposal["end"]), q.query_time)
        return bounds, result


    def count_events(self, q, bounds):
        start, end = bounds
        if not 0 <= start < end <= q.query_time:
            raise ValueError("Unsafe counting range")
        n = min(80, max(2, math.ceil(2 * (end - start))))
        times = [start + (end - start) * (i + .5) / n for i in range(n)]
        review = self.inspect(q, """Audit one activity chronologically without multiple-choice hints.
Determine the counting unit first. Use distinct physical objects if the question counts objects.
For sheets in a folder, log distinct sheets actually separated, include an initially visible sheet
once; reversing a turn or showing another side is not a new sheet. For fasteners, count distinct
fastening sites with observed engagement and release, not turns, taps, or repeat tightening.
For repeated actions, count completion of each separate cycle. Track identities across frames.
A stable shift in drill contact to a different site and release can support a distinct fastening.
For sheets, never count a new sheet for repeated frames of the same sheet.
Record only a visible change to a DIFFERENT sheet or site, not a row per frame.
Do not extrapolate hidden items. Give one frame index for each confirmed unit, in time order.
Return only JSON {"unit":"...", "events":[{"id":"stable unit id","frame":0,"proof":"brief visible cue"}],
"uncertain":true or false,"limitation":"what is missing"}.
If a unit appears repeatedly give it the same id. Use IDs shorter than 5 characters and proofs of 2-4 words. Do not include guesses.""",
                              times, side=512, limit=2300)
        try:
            ledger = unique_events(review["result"].get("events"), times)
        except ValueError:
            # Never reinterpret a hallucinated frame index as a timestamp.
            return dict(**review, bounds=bounds, ledger=[], count=None, option=None,
                        needs_review=True, invalid_refs=True)
        option = match_count(len(ledger), q.choices)
        return dict(**review, bounds=bounds, ledger=ledger, count=len(ledger), option=option,
                    needs_review=review["result"].get("uncertain") is not False or not option)


def unique_events(events, times):
    if not isinstance(events, list):
        raise ValueError("Invalid event ledger")
    seen = set()
    result = []
    for e in events:
        if not isinstance(e, dict):
            raise ValueError("Invalid event")
        key = str(e.get("id") or "").strip().casefold()
        i = e.get("frame")
        if not key or type(i) is not int or not 0 <= i < len(times) or not e.get("proof"):
            raise ValueError("Untraceable event")
        if key not in seen:
            result.append(dict(e, second=times[i]))
            seen.add(key)
    return sorted(result, key=lambda e: e["second"])


def match_count(n, choices):
    words = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
             "fourteen fifteen sixteen seventeen eighteen nineteen twenty").split()
    values = {str(n)}
    if 0 <= n < len(words):
        values.add(words[n])
    matches = [k for k, v in zip("ABCD", choices) if v.lower().strip() in values]
    return matches[0] if len(matches) == 1 else None



# Conservative language filter for a proposed question, separate from the VLM.
# Suppressing a follow-up is not proof that the reference is unique.
_SCOPE = re.compile(
    r"\b(?:overall|main|dominant|primary|first|last|earlier|later|previous|before|after)\b"
    r"|\b\d{1,2}:\d{2}\b|\b(?:that|which|where|when)\s+(?:I|we|you)\s+\w+"
    r"|\b\w+\s+(?:I|we|you)\s+(?:used|picked|moved|handled|held|opened|closed|placed)\b"
    r"|\b(?:red|yellow|blue|green|orange|black|white|purple|brown|gray|beige|striped|spotted)\b",
    re.I,
)


def guarded_followup(question, proposed):
    """Only inspect public text. Do not name answer options in a clarification."""
    if not proposed or _SCOPE.search(question):
        return ""
    if needs_count(question):
        return "Which activity or time period should I count, and what should count as one?"
    if re.search(r"\bcolou?r\b", question, re.I):
        return "Which one or which part do you mean? You can describe the time or the action."
    return "Which one do you mean? You can describe its appearance or when you handled it."


def clarified_input(q, reply):
    from dataclasses import replace
    if not reply.strip():
        raise ValueError("Clarification needs a reply")
    return replace(q, question=q.question + "\nUser clarification: " + reply.strip())



def same_intent(question, rewritten):
    """Reject obvious changes from a location query to an identity question, etc."""
    def kind(s):
        if needs_count(s):
            return "count"
        if re.match(r"^\s*where\b", s, re.I):
            return "where"
        if re.match(r"^\s*what\s+(?:\w+\s+)?colou?r\b", s, re.I):
            return "color"
        return s.lower().strip().split(" ")[0]
    return kind(question) == kind(rewritten)
