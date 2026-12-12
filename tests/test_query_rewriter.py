from pathlib import Path

from egomemory.query_rewriter import QUERY_REWRITE_PROMPT_VERSION, EgoRAGQueryRewriter


def test_rewrite_prompt_contains_only_question() -> None:
    question = "Where was the spanner before I carried it?"
    prompt = EgoRAGQueryRewriter._prompt(question)
    assert question in prompt
    assert "choices" not in prompt.lower()
    assert "temporal_windows" not in prompt
    assert "answer" in prompt.lower()  # only the instruction not to answer


def test_rewrite_cache_schema_can_roundtrip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SILICONFLOW_API_KEY", "test-only")
    rewriter = EgoRAGQueryRewriter(tmp_path, retries=1)
    question = "What color was the file?"
    prompt = rewriter._prompt(question)
    import hashlib

    digest = hashlib.sha256(
        (QUERY_REWRITE_PROMPT_VERSION + rewriter.client.model + prompt).encode("utf-8")
    ).hexdigest()[:24]
    (tmp_path / f"rewrite_{digest}.json").write_text(
        '{"search_query":"file folder color","raw_response":"{}",'
        '"latency_ms":1,"input_tokens":2,"output_tokens":3,"error":null}',
        encoding="utf-8",
    )
    result = rewriter.rewrite(question)
    assert result.search_query == "file folder color"
    assert result.cache_hit is True
