from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

from .memory_bank import ClipMemory, TemporalSummary
from .time_utils import format_clock
from .vlm_client import VisionLanguageClient, _retry_delay, _retryable


SUMMARY_PROMPT_VERSION = "egorag_hierarchy_summary_v3"


class QwenHierarchySummarizer:
    def __init__(self, client: VisionLanguageClient, cache_dir: str | Path):
        self.client = client
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def summarize(self, summary_id: str, level: str, source: str) -> dict:
        word_limits = {"chunk": 120, "hour": 300, "day": 500}
        token_limits = {"chunk": 900, "hour": 1400, "day": 2000}
        format_rule = {
            "chunk": "Return one compact paragraph.",
            "hour": "Return exactly 8 chronological bullet points; each bullet is one sentence of at most 20 words.",
            "day": "Return exactly 12 chronological bullet points; each bullet is one sentence of at most 20 words.",
        }[level]
        prompt = f"""Summarize these chronological egocentric clip captions at the {level} level.
Retain people, objects, actions, locations, decisions, state changes, and important speech.
Merge repetition, preserve chronological order, state uncertainty, and add no facts.
Do not repeat every input line. Return only a compressed factual summary below
{word_limits[level]} words, without preamble or analysis.
{format_rule}

Captions:
{source}
"""
        digest = hashlib.sha256(
            (SUMMARY_PROMPT_VERSION + self.client.model + summary_id + prompt).encode("utf-8")
        ).hexdigest()[:24]
        cache_path = self.cache_dir / f"{summary_id}_{digest}.json"
        if cache_path.exists():
            value = json.loads(cache_path.read_text(encoding="utf-8"))
            if value.get("finish_reason") != "length":
                value["cache_hit"] = True
                return value
        last_error = None
        for attempt in range(self.client.retries):
            started = time.perf_counter()
            try:
                response = self.client.client.chat.completions.create(
                    model=self.client.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=token_limits[level],
                )
                value = {
                    "summary_id": summary_id,
                    "level": level,
                    "summary": response.choices[0].message.content or "",
                    "latency_ms": round((time.perf_counter() - started) * 1000),
                    "input_tokens": getattr(response.usage, "prompt_tokens", None),
                    "output_tokens": getattr(response.usage, "completion_tokens", None),
                    "cache_hit": False,
                    "prompt_version": SUMMARY_PROMPT_VERSION,
                    "model": response.model or self.client.model,
                    "finish_reason": response.choices[0].finish_reason,
                }
                cache_path.write_text(
                    json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                if value["finish_reason"] == "length":
                    raise RuntimeError(f"{level} summary reached the token limit")
                return value
            except Exception as error:
                last_error = error
                if attempt + 1 < self.client.retries and _retryable(error):
                    time.sleep(_retry_delay(error, attempt))
                else:
                    break
        raise RuntimeError(f"Hierarchy summary failed: {last_error}") from last_error


def qwen_summarize_hierarchy(
    clips: list[ClipMemory],
    hours: list[TemporalSummary],
    days: list[TemporalSummary],
    summarizer: QwenHierarchySummarizer,
) -> tuple[list[TemporalSummary], list[TemporalSummary], list[dict]]:
    clip_by_id = {clip.clip_id: clip for clip in clips}
    results = []
    summarized_hours = []
    for hour in hours:
        members = [clip_by_id[clip_id] for clip_id in hour.child_ids]
        chunk_summaries = []
        for chunk_index in range(0, len(members), 15):
            chunk = members[chunk_index : chunk_index + 15]
            chunk_source = "\n".join(
                f"[{format_clock(clip.start_time)}-{format_clock(clip.end_time)}] {clip.visual_caption}"
                for clip in chunk
            )
            chunk_id = f"{hour.summary_id}_chunk{chunk_index // 15:02d}"
            chunk_result = summarizer.summarize(chunk_id, "chunk", chunk_source)
            results.append(chunk_result)
            chunk_summaries.append(
                f"[{format_clock(chunk[0].start_time)}-{format_clock(chunk[-1].end_time)}] "
                f"{chunk_result['summary']}"
            )
        source = "\n".join(chunk_summaries)
        result = summarizer.summarize(hour.summary_id, "hour", source)
        results.append(result)
        summarized_hours.append(
            replace(
                hour,
                summary=result["summary"],
                raw={
                    "summary_method": "qwen3_vl_8b",
                    "prompt_version": result["prompt_version"],
                    "model": result["model"],
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                },
            )
        )
    hour_by_id = {hour.summary_id: hour for hour in summarized_hours}
    summarized_days = []
    for day in days:
        members = [hour_by_id[hour_id] for hour_id in day.child_ids]
        source = "\n".join(
            f"[{format_clock(hour.start_time)}-{format_clock(hour.end_time)}] {hour.summary}"
            for hour in members
        )
        result = summarizer.summarize(day.summary_id, "day", source)
        results.append(result)
        summarized_days.append(
            replace(
                day,
                summary=result["summary"],
                raw={
                    "summary_method": "qwen3_vl_8b",
                    "prompt_version": result["prompt_version"],
                    "model": result["model"],
                    "input_tokens": result["input_tokens"],
                    "output_tokens": result["output_tokens"],
                },
            )
        )
    return summarized_hours, summarized_days, results

