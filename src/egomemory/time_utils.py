from __future__ import annotations

import re


_CLOCK_RE = re.compile(r"^(\d{2})(\d{2})(\d{2})(\d{2})$")


def parse_clock(value: str | int) -> float:
    """Parse EgoLife's HHMMSScc clock value into seconds since midnight."""
    text = str(value).strip().zfill(8)
    match = _CLOCK_RE.fullmatch(text)
    if not match:
        raise ValueError(f"Invalid EgoLife clock value: {value!r}")
    hour, minute, second, centisecond = map(int, match.groups())
    if hour > 23 or minute > 59 or second > 59:
        raise ValueError(f"Out-of-range EgoLife clock value: {value!r}")
    return hour * 3600 + minute * 60 + second + centisecond / 100


def format_clock(seconds: float) -> str:
    """Format seconds since midnight as HH:MM:SS.cc."""
    centiseconds = round(seconds * 100)
    hour, remainder = divmod(centiseconds, 360000)
    minute, remainder = divmod(remainder, 6000)
    second, centisecond = divmod(remainder, 100)
    return f"{hour:02d}:{minute:02d}:{second:02d}.{centisecond:02d}"

