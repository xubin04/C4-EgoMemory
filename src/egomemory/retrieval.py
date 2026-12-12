from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re

from .srt_memory import Observation


_LATIN_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[\u3400-\u9fff]+")
_ENGLISH_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "did",
    "do",
    "does",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "the",
    "to",
    "was",
    "were",
    "what",
    "where",
    "which",
    "who",
}


def tokenize(text: str) -> list[str]:
    """Dependency-free tokens for mixed Chinese/English short observations."""
    normalized = text.lower()
    tokens = [
        token for token in _LATIN_RE.findall(normalized) if token not in _ENGLISH_STOPWORDS
    ]
    for span in _CJK_RE.findall(normalized):
        tokens.extend(span)
        tokens.extend(span[index : index + 2] for index in range(len(span) - 1))
    return tokens


@dataclass(frozen=True)
class RetrievalHit:
    observation: Observation
    score: float
    rank: int


class BM25Retriever:
    def __init__(self, observations: list[Observation], k1: float = 1.5, b: float = 0.75):
        self.observations = observations
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(tokenize(item.text)) for item in observations]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = sum(self.lengths) / max(len(self.lengths), 1)
        document_frequency: Counter[str] = Counter()
        for counts in self.term_counts:
            document_frequency.update(counts.keys())
        total = len(observations)
        self.idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def _score(self, query_tokens: list[str], index: int) -> float:
        counts = self.term_counts[index]
        length = self.lengths[index]
        score = 0.0
        for token in query_tokens:
            frequency = counts.get(token, 0)
            if not frequency:
                continue
            denominator = frequency + self.k1 * (
                1 - self.b + self.b * length / max(self.average_length, 1e-9)
            )
            score += self.idf.get(token, 0.0) * frequency * (self.k1 + 1) / denominator
        return score

    def search(
        self,
        query: str,
        query_time: float,
        top_k: int = 5,
        video_id: str | None = None,
    ) -> list[RetrievalHit]:
        """Retrieve only complete observations at or before the question time."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        query_tokens = tokenize(query)
        scored: list[tuple[float, int]] = []
        for index, observation in enumerate(self.observations):
            if observation.end_time > query_time:
                continue
            if video_id is not None and observation.video_id != video_id:
                continue
            score = self._score(query_tokens, index)
            if score > 0:
                scored.append((score, index))
        scored.sort(key=lambda item: (item[0], self.observations[item[1]].end_time), reverse=True)
        return [
            RetrievalHit(self.observations[index], score, rank)
            for rank, (score, index) in enumerate(scored[:top_k], start=1)
        ]

