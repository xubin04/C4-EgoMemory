from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

from .vlm_client import VisionLanguageClient, _retry_delay, _retryable, parse_json_object


QUERY_REWRITE_PROMPT_VERSION = "egorag_public_question_v1"


@dataclass(frozen=True)
class QueryRewriteResult:
    search_query: str
    raw_response: str
    latency_ms: int
    input_tokens: int | None
    output_tokens: int | None
    cache_hit: bool
    error: str | None = None


class EgoRAGQueryRewriter:
    """Paper-style re-querying that can see only the public question text.

    The answer choices and all ground-truth fields are intentionally absent from
    this interface.  A failed rewrite falls back to the original question so a
    provider outage cannot change the evaluation sample count.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        retries: int = 3,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = VisionLanguageClient(
            provider=provider,
            model=model,
            max_tokens=180,
            retries=retries,
        )

    @staticmethod
    def _prompt(question: str) -> str:
        return f"""Rewrite this egocentric-memory question into a short search query for
30-second factual video captions. Keep the named objects and actions, add common visual
synonyms, and express before/after/first/last relations when present. Do not answer the
question, guess a value, or add a location, color, person, or object not stated in it.
Return JSON only: {{"search_query":"..."}}

Question: {question}
"""

    def rewrite(self, question: str) -> QueryRewriteResult:
        prompt = self._prompt(question)
        digest = hashlib.sha256(
            (QUERY_REWRITE_PROMPT_VERSION + self.client.model + prompt).encode("utf-8")
        ).hexdigest()[:24]
        cache_path = self.cache_dir / f"rewrite_{digest}.json"
        if cache_path.exists():
            value = json.loads(cache_path.read_text(encoding="utf-8"))
            return QueryRewriteResult(**value, cache_hit=True)

        last_error: Exception | None = None
        for attempt in range(self.client.retries):
            started = time.perf_counter()
            try:
                response = self.client.client.chat.completions.create(
                    model=self.client.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=180,
                )
                raw = response.choices[0].message.content or ""
                value = parse_json_object(raw)
                rewritten = str(value.get("search_query") or "").strip()
                if not rewritten:
                    raise ValueError("query rewrite returned an empty search_query")
                usage = response.usage
                stored = {
                    "search_query": f"{question} {rewritten}",
                    "raw_response": raw,
                    "latency_ms": round((time.perf_counter() - started) * 1000),
                    "input_tokens": getattr(usage, "prompt_tokens", None),
                    "output_tokens": getattr(usage, "completion_tokens", None),
                    "error": None,
                }
                cache_path.write_text(
                    json.dumps(stored, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                return QueryRewriteResult(**stored, cache_hit=False)
            except Exception as error:
                last_error = error
                if attempt + 1 < self.client.retries and _retryable(error):
                    time.sleep(_retry_delay(error, attempt))
                else:
                    break

        stored = {
            "search_query": question,
            "raw_response": "",
            "latency_ms": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "error": f"{type(last_error).__name__}: {last_error}",
        }
        cache_path.write_text(
            json.dumps(stored, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return QueryRewriteResult(**stored, cache_hit=False)
