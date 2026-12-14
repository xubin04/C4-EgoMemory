from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from egomemory.ac_service import ACService
from egomemory.memory_bank import ClipMemory, HierarchicalMemoryBank
from egomemory.official_egorag import (
    Calls, SiliconFlow, _dispatch, as_selection, clock, make_diary, mean_cosine, requery,
    source_rows, unique_top, visual_rank, retrieve,
)
from egomemory.qaego4d import PublicGroundVQAQuestion


def question(cut=30):
    return PublicGroundVQAQuestion("id", "dev", "v", Path("demo.mp4"), 60, cut, "Where?", tuple("abcd"))


def memory():
    clips = [ClipMemory.from_dict(dict(clip_id=key, video_id=v, date="DAY1", start_time=start,
                                      end_time=start+30, video_path="demo.mp4",
                                      evidence_frames=[dict(frame_id="f0", timestamp=start+2)],
                                      visual_caption=key, transcript="speech"))
             for key, v, start in [("past", "v", 0), ("future", "v", 30), ("other", "w", 0)]]
    return HierarchicalMemoryBank(clips, [], [])


def test_clock_and_cutoff_do_not_round_into_future():
    assert clock(3700.25) == "01014025"
    rows, lookup = source_rows(memory(), question())
    assert rows[0]["text"] == "past\nspeech"
    assert list(lookup) == ["DAY1-00000000-00003000"]
    with pytest.raises(ValueError):
        source_rows(memory(), question(29.999))


def test_rank_duplicates_and_fusion():
    docs = dict(ids=["x_2", "x_0", "y_1", "z_0"], distances=[0.1, 0.2, 0.3, 0.4])
    assert unique_top(docs)["ids"] == ["x_2", "y_1", "z_0"]
    reverse = dict(ids=docs["ids"][::-1], distances=docs["distances"][::-1])
    assert mean_cosine([docs, reverse]) == docs
    vectors = {k: np.array([[v]]) for k, v in zip("xyz", (0.2, 0.1, 0.8))}
    assert visual_rank(docs, vectors, np.ones(1), 1)["ids"][0] == "z_0"


def test_offline_never_calls_missing_api(tmp_path):
    with pytest.raises(RuntimeError, match="Cache miss"):
        SiliconFlow(tmp_path, offline=True).complete("model", "sys", "query", 8)


class Stub:
    def __init__(self):
        self.prompts = []

    def complete(self, model, system, prompt, limit):
        self.prompts.append(prompt)
        return {"text": "Keywords: [open file]"}, False


def test_only_safe_diary_and_public_requery():
    api = Stub()
    events = SimpleNamespace(system_message_min="m", system_message_hour="h", system_message_day="d")
    _, lookup = source_rows(memory(), question())
    diary = make_diary(events, lookup, api, "stub")
    assert diary["days"][0]["end_time"] == 3000
    assert len(api.prompts) == 3
    assert all("other" not in p and "future" not in p for p in api.prompts)
    mod = SimpleNamespace(RagAgent=FakeAgent, query_prompt="rewrite")
    item = requery(mod, question(), Calls(api, "stub"))
    assert item["keywords"] == "open file"
    assert not {"answer", "target_time", "ground_truth", "temporal_windows"}.intersection(item)


class FakeAgent:
    def __init__(self, database_t):
        self.database_t = database_t

    def parse_query(self, item):
        return item["question"], None, "options", "00003000", "DAY1"

    def get_range(self, *args):
        return 1, 0, 10

    def query(self, item, hours, days):
        assert (hours, days) == (["h"], ["d"])
        bounds = self.get_range()
        ids = ["DAY1-00000000-00003000_0"] if bounds[2] == 3000 else []
        docs = dict(ids=ids, distances=[0.2]*len(ids))
        return [dict(docs=docs, query_range=bounds)], item["question"], "options"


def test_empty_route_and_service_checks():
    bank, q = memory(), question()
    _, lookup = source_rows(bank, q)
    module = SimpleNamespace(RagAgent=FakeAgent, query_prompt="q")
    query = retrieve(module, FakeAgent(None), dict(hours=["h"], days=["d"]), q,
                     lookup, Stub(), "stub", "clip")
    assert query["fallback"] == "empty_range"
    assert query["evidence"][0]["frame_ids"] == ["f0"]
    select = lambda *_: as_selection(q, query, bank)
    service = ACService("v", None, official_retriever=select)
    assert service.select_evidence(30, "Where?", "M2-Official").interval_timestamps == [(0, 30)]
    with pytest.raises(ValueError):
        service.select_evidence(10, "Where?", "M2-Official")
    query["evidence"][0]["clip_id"] = "other"
    with pytest.raises(ValueError):
        select()
    with pytest.raises(LookupError):
        _dispatch("unbound")


def test_invalid_rerank_never_creates_evidence():
    from egomemory.official_egorag import rerank
    lookup = {str(i): SimpleNamespace(start_time=i*30, visual_caption="clip", transcript="") for i in range(4)}
    docs = {"ids": [f"{i}_0" for i in range(4)], "distances": [.1, .2, .3, .4]}
    result = rerank(docs, "Where?", lookup, lambda *a, **kw: "[3,3,99]")
    assert result["rank_repaired"]
    assert result["ids"] == ["3_0", "0_0", "1_0"]
    assert result["distances"] == [.4, .1, .2]


def test_dev_controls_use_identical_candidates_and_empty_card_prompts():
    import json
    base = Path(__file__).resolve().parents[1] / "results/groundvqa/dev"
    def read(directory):
        path = base / directory / "predictions.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
        return {(r["model"], r["question_id"]): r for r in rows if r["unit"] == "clip"}
    cards = read("official")
    bypass = read("official_bypass")
    assert cards.keys() == bypass.keys() and len(cards) == 40
    for key, row in cards.items():
        assert row["evidence"] == bypass[key]["evidence"]
        assert len({e["clip_id"] for e in row["evidence"]}) == 3
        if not row["cards"]:
            assert row["calls"][-1]["request_id"] == bypass[key]["calls"][-1]["request_id"]
