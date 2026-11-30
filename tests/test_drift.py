import json

import pytest
from fakes import FakeLLM, text_row

from production_rag.core.graph.base import FALLBACK, Retrieval, context_row
from production_rag.core.graph.communities import Community, CommunityIndex, Report
from production_rag.core.llm import Usage
from production_rag.core.models import Row, SpecResult
from production_rag.methods import METHOD_NAMES
from production_rag.methods.drift import pipeline as drift


def _step(answer, follow_ups):
    return json.dumps({"answer": answer, "follow_ups": follow_ups})


def replies(primer: str, step=lambda follow_up: _step(f"A({follow_up})", [f"{follow_up}?"])):
    def reply(messages):
        if messages[0]["content"].startswith("Give an intermediate"):
            return primer
        follow_up = messages[-1]["content"].split("<follow_up>\n")[1].split("\n")[0]
        return step(follow_up)

    return reply


@pytest.fixture
def stubbed(monkeypatch):
    """Communities and local search stubbed; returns the list of local-search questions."""
    index = CommunityIndex(
        {"0-0": Community("0-0", 0, None, ["a", "b", "c"])},
        {"0-0": Report("Team", "summary", ["finding"], 5.0)},
    )
    monkeypatch.setattr(drift, "load_communities", lambda *a: index)

    async def hits(deps, name, vector, limit):
        return [Row(id="0-0", doc_id="0-0", text="", score=1.0)]

    monkeypatch.setattr(drift, "search_items", hits)
    asked: list[str] = []

    async def local(q, collection, deps, *, model, k, deadline_ms, root):
        asked.append(q)
        rows = [text_row(q, doc_id=q, score=0.5), text_row("shared", doc_id="s", score=len(q))]
        result = SpecResult(status="ok", rows=rows, elapsed_ms=0)
        return Retrieval(result, context=[context_row("entities", f"ctx {q}")])

    monkeypatch.setattr(drift, "retrieve_local", local)
    return asked


async def test_drift_runs_primer_then_local_follow_ups(deps, stubbed):
    llm = FakeLLM(replies(_step("primer answer", ["f1", "f2", "f3"])))
    got = await drift.retrieve("question", "c", deps, llm)
    assert stubbed == ["f1", "f2", "f3", "f1?", "f2?", "f3?"]
    assert len(llm.calls) == 1 + 3
    assert got.usage == Usage(40, 20) and got.result.error is None


async def test_follow_ups_are_capped_and_deduped(deps, stubbed):
    primer = _step("p", ["Question", "f1", "F1", "f2", "f3", "f4"])
    llm = FakeLLM(replies(primer, step=lambda f: _step("a", ["f2", "new"])))
    await drift.retrieve("question", "c", deps, llm)
    assert stubbed == ["f1", "f2", "f3", "new"]


async def test_unusable_primer_falls_back(deps, stubbed):
    llm = FakeLLM(replies("nope"))
    result, usage = await drift.search("question", "c", deps, llm)
    assert result.error == FALLBACK and result.rows and usage == Usage(10, 5)
    assert stubbed == []


async def test_failed_step_keeps_local_rows_and_flags(deps, stubbed):
    llm = FakeLLM(replies(_step("p", ["f1"]), step=lambda f: "nope"))
    got = await drift.retrieve("question", "c", deps, llm)
    assert got.result.error == FALLBACK
    assert stubbed == ["f1"] and {r.doc_id for r in got.result.rows} == {"f1", "s"}


async def test_chunks_merge_by_best_score(deps, stubbed):
    llm = FakeLLM(replies(_step("p", ["f1", "longer f2"]), step=lambda f: _step("a", [])))
    got = await drift.retrieve("question", "c", deps, llm, k=10)
    ids = [r.doc_id for r in got.result.rows]
    assert ids.count("s") == 1
    assert got.result.rows[0].doc_id == "s" and got.result.rows[0].score == len("longer f2")


async def test_context_starts_with_primer(deps, stubbed):
    llm = FakeLLM(replies(_step("primer answer", ["f1"]), step=lambda f: _step("step", [])))
    got = await drift.retrieve("question", "c", deps, llm)
    assert got.context[0].title == "primer" and got.context[0].text == "primer answer"
    assert got.context[1].title == "follow-up 1"
    assert got.context[1].text == "f1\nstep\nctx f1"


def test_estimate_query_is_positive():
    assert drift.estimate_query("q") > drift.FOLLOW_UPS * drift.STEP_MAX_TOKENS


def test_drift_registered():
    assert "drift" in METHOD_NAMES
    assert drift.VARIANTS == {} and drift.DEFAULT is None
