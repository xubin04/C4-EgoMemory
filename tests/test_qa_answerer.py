from egomemory.qa_answerer import _parse_answer, _question_prompt


def test_truncated_json_recovers_forced_choice() -> None:
    answer, reason, evidence_ids = _parse_answer(
        '{"answer":"B","answer_text":"gray","reason":"repeated text'
    )
    assert answer == "B"
    assert evidence_ids == []
    assert reason


def test_prompt_has_no_empty_bilingual_separator_and_forces_choice() -> None:
    item = {
        "choice_a": "red",
        "choice_b": "gray",
        "choice_c": "beige",
        "choice_d": "black",
        "query_time": {"date": "DAY1", "time": "00010000"},
        "question": "What color was the rug?",
    }
    prompt = _question_prompt(item, "gray rug")
    assert "UNKNOWN" not in prompt
    assert "A. red /" not in prompt
    assert "B. gray" in prompt
    assert "objects that are merely" in prompt
    assert "count completed actions/items" in prompt
