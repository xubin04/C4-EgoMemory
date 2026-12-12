from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np
from openai import OpenAI


class SemanticEmbeddingClient:
    """Cached SiliconFlow text embeddings for EgoRAG semantic similarity.

    The official EgoRAG implementation stores caption sentences in Chroma and
    retrieves them with OpenCLIP embeddings.  This adapter keeps the repository
    lightweight while providing the same semantic-retrieval role through an
    OpenAI-compatible endpoint.  It never receives choices or evaluation labels.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        provider: str = "siliconflow",
        model: str = "Qwen/Qwen3-Embedding-0.6B",
        dimensions: int = 1024,
        batch_size: int = 64,
    ):
        if provider != "siliconflow":
            raise ValueError("semantic embeddings currently support siliconflow only")
        api_key = os.environ.get("SILICONFLOW_API_KEY")
        if not api_key:
            raise RuntimeError("Missing API key for provider siliconflow")
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.siliconflow.cn/v1",
            timeout=75.0,
            max_retries=2,
        )
        self.api_calls = 0
        self.input_tokens = 0

    def _cache_path(self, text: str) -> Path:
        value = f"{self.model}\n{self.dimensions}\n{text}"
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    @staticmethod
    def _normalize(vector: Sequence[float]) -> list[float]:
        array = np.asarray(vector, dtype=np.float32)
        norm = float(np.linalg.norm(array))
        if norm == 0:
            return array.tolist()
        return (array / norm).tolist()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        cleaned = [str(text).strip() or "[empty]" for text in texts]
        output: list[list[float] | None] = [None] * len(cleaned)
        missing: dict[str, list[int]] = {}
        for index, text in enumerate(cleaned):
            path = self._cache_path(text)
            if path.exists():
                output[index] = json.loads(path.read_text(encoding="utf-8"))["embedding"]
            else:
                missing.setdefault(text, []).append(index)

        values = list(missing)
        for start in range(0, len(values), self.batch_size):
            batch = values[start : start + self.batch_size]
            response = self.client.embeddings.create(
                model=self.model,
                input=batch,
                dimensions=self.dimensions,
                encoding_format="float",
            )
            self.api_calls += 1
            usage = getattr(response, "usage", None)
            self.input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
            for text, item in zip(batch, response.data):
                vector = self._normalize(item.embedding)
                self._cache_path(text).write_text(
                    json.dumps(
                        {"model": self.model, "dimensions": self.dimensions, "embedding": vector}
                    ),
                    encoding="utf-8",
                )
                for index in missing[text]:
                    output[index] = vector

        if any(vector is None for vector in output):
            raise RuntimeError("embedding response did not cover every input")
        return [vector for vector in output if vector is not None]

    def similarities(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        vectors = np.asarray(self.embed([query, *documents]), dtype=np.float32)
        return (vectors[1:] @ vectors[0]).tolist()
