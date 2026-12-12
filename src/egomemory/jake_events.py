"""M2+ ablations over causal EgoLifeCap candidate windows. No label access."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .egolifeqa import seconds

POLICIES = (
    "clock",
    "events",
    "event_terms",
    "window",
    "event_window",
    "window_terms",
    "event_soft",
)
WINDOW = ("window", "event_window", "window_terms")
TERMS = ("event_terms", "window_terms")
VERSION = "jake-event-ablation-1"

_NUMBERS = {
    w: str(i)
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        ]
    )
}
_PERIODS = {
    "morning": (5, 12),
    "noon": (11, 14),
    "afternoon": (12, 18),
    "evening": (17, 24),
    "night": (17, 24),
}


def time_interval(value, now):
    """English time option -> absolute seconds. Parse entire strings, never fragments in distractors."""
    text = re.sub(r"^about\s+", "", value.lower().strip().strip("."))
    text = re.sub(r"\b[a-z]+\b", lambda m: _NUMBERS.get(m[0], m[0]), text)
    if text.endswith(" ago"):
        text = text[:-4]
        text = re.sub(r"\bhalf an? ", "0.5 ", text)
        text = re.sub(r"\ban? (?=(?:hour|minute|day))", "1 ", text)
        text = re.sub(r"(\d+) and a half ", r"\1.5 ", text)
        text = re.sub(r"(\d+) (day|hour|minute)s? and a half", r"\1.5 \2", text)
        unit = r"(\d+(?:\.\d+)?) (day|hour|minute)s?"
        if not re.fullmatch(unit + r"(?: " + unit + r")*", text):
            return None
        age = sum(
            float(n) * {"day": 86400, "hour": 3600, "minute": 60}[u]
            for n, u in re.findall(unit, text)
        )
        if age <= 0:
            return None
        # Approximate answers denote bins, not exact video clock ticks.
        radius = min(1800, age / 2) if age < 86400 else 43200
        return int(now - age - radius), int(now - age + radius)
    date = now // 86400
    match = re.fullmatch(
        r"(?:the )?(day|night|afternoon|morning) before yesterday(?: at (noon))?", text
    )
    if match:
        date -= 2
        part = match[2] or match[1]
    else:
        match = re.fullmatch(
            r"(?:(this|today|yesterday|last)(?: at)? )?(morning|noon|afternoon|evening|night|yesterday|today)",
            text,
        )
        if not match or text in _PERIODS:
            return None
        if match[1] in ("last", "yesterday") or text == "yesterday":
            date -= 1
        part = match[2]
    start, end = _PERIODS.get(part, (0, 24))
    return date * 86400 + start * 3600, date * 86400 + end * 3600


def window_prefix(q, clips, valid):
    """Local equivalent of the upstream search-range prompt. No answer letter is used."""
    now = (q.day - 1) * 86400 + seconds(q.time)
    intervals = [time_interval(value, now) for value in q.choices]
    if intervals and all(intervals):
        end = min(now, max(b for a, b in intervals))
        rule = "options"
    elif any(intervals) or any(
        re.search(r"\b(morning|noon|afternoon|evening|ago)\b", v, re.IGNORECASE)
        for v in q.choices
    ):
        return valid, "ambiguous"
    else:
        end = now - 300
        rule = "five_minutes"
    take = [i for i in valid if (clips[i]["day"] - 1) * 86400 + clips[i]["end"] <= end]
    if len(take) < 3:
        return valid, "sparse"
    return take, rule


def soft_penalty(q, clips, valid, profile):
    """Keep every completed candidate. Treat the estimated upper bound as a preference."""
    prefix, rule = window_prefix(q, clips, valid)
    weights = np.zeros(len(valid))
    if rule != "five_minutes" or not profile.recent:
        weights[len(prefix) :] = -0.08
    return weights


@dataclass(frozen=True)
class Intent:
    dates: tuple[int, ...]
    period: tuple[int, int] | None
    recent: bool
    previous: bool
    repeat: bool


def intent(question):
    """Resolve explicit dates relative to the question, without using answer choices."""
    text = question.chinese + " " + question.question.lower()
    recent = bool(re.search(r"刚才|刚刚|just now|a moment ago", text))
    previous = bool(
        re.search(r"上次|上一次|最后一次|last time|previous time|the last time", text)
    )
    repeat = bool(
        re.search(
            r"一般|总是|经常|习惯|每次|平时|通常|几次|一共|相比|对比|每天|每次|"
            r"\b(?:usually|often|generally|always|every time|how many times|compared to)\b",
            text,
        )
    )
    dates = set()
    if re.search("前天|the day before yesterday", text):
        dates.add(question.day - 2)
        text = text.replace("the day before yesterday", "")
    if re.search("昨天|昨晚|昨日|yesterday|last night", text):
        dates.add(question.day - 1)
    if re.search("今天|今晚|今早|今日|today|this morning|tonight", text) or recent:
        dates.add(question.day)
    for num in re.findall(r"\bday\s*([1-7])\b", text):
        dates.add(int(num))
    periods = [
        window
        for expression, window in [
            ("早上|今早|上午|morning", (5, 12)),
            (r"中午|\bnoon\b", (11, 14)),
            ("下午|afternoon", (12, 18)),
            ("晚上|昨晚|今晚|evening|night", (17, 24)),
        ]
        if re.search(expression, text)
    ]
    # A future plan may have been discussed earlier. Avoid inferring the plan's date.
    if re.search("计划|打算|plan to|planning|tomorrow|明天", text):
        dates.clear()
        periods = []
    return Intent(
        tuple(sorted(d for d in dates if 0 < d <= question.day)),
        periods[0] if len(periods) == 1 else None,
        recent,
        previous,
        repeat,
    )


def time_weights(q, clips, valid, profile):
    day = np.asarray([clips[i]["day"] for i in valid])
    ends = np.asarray([clips[i]["end"] for i in valid])
    age = (q.day - day) * 86400 + seconds(q.time) - ends
    if np.any(age < 0):
        raise ValueError("Future event candidate")
    bias = np.zeros(len(valid))
    if profile.dates:
        bias[np.isin(day, profile.dates)] += 0.12
    if profile.period:
        hour = (ends - 1) // 3600
        left, right = profile.period
        bias[(hour >= left) & (hour < right)] += 0.045
    if profile.recent:
        bias += 0.10 * np.exp(-age / 900)
    elif profile.previous and not profile.repeat:
        # Discourage the ongoing action while preserving the ability to select it.
        bias -= 0.10 * np.exp(-age / 180)
    return bias


def phrases(text):
    """Only literal name tokens and adjacent Chinese characters, never options."""
    words = set(re.findall(r"[a-z]{2,}", text.lower()))
    for part in re.findall(r"[\u4e00-\u9fff]+", text):
        words.update(part[i : i + 2] for i in range(len(part) - 1))
    return words


class Terms:
    def __init__(self, docs):
        # Store per-clip terms without collection statistics from future clips.
        self.clips = [phrases(d) for d in docs]

    def weights(self, q, valid):
        tokens = phrases(q.chinese)
        overlap = [self.clips[i] & tokens for i in valid]
        counts = {}
        for matched in overlap:
            for token in matched:
                counts[token] = counts.get(token, 0) + 1
        weights = {t: np.log((1 + len(valid)) / (1 + n)) for t, n in counts.items()}
        denominator = sum(weights[t] for t in sorted(weights)) or 1
        return 0.12 * np.asarray(
            [sum(weights[t] for t in sorted(group)) / denominator for group in overlap]
        )


def rank_events(clips, indices, scores, spread):
    """Greedily downweight repeated views of one event for habit/count questions."""
    pool = list(indices)
    selected = []
    while pool and len(selected) < 3:

        def value(i):
            c = clips[i]
            penalty = 0.0
            if spread and any(
                c["day"] == clips[j]["day"]
                and abs(c["start"] - clips[j]["start"]) < 300
                for j in selected
            ):
                penalty = 0.045
            return float(scores[i]) - penalty

        winner = max(pool, key=value)
        selected.append(winner)
        pool.remove(winner)
    return selected
