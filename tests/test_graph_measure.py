import json

import pytest
from fakes import FakeLLM, extraction_json

from production_rag.core.cache import DiskCache
from production_rag.core.eval import graph_measure
from production_rag.core.eval.graph_measure import measure, prompt_check, sample_chunks
from production_rag.core.graph.extract import Entity, Extraction, ExtractionRun
from production_rag.core.indexing import Chunk
from production_rag.core.llm import Usage
from production_rag.core.store import point_id

pytest.importorskip("networkx")


def _run(chunks, failures, names_per_chunk, verbatim_per_chunk):
    """Parsed chunks get `names_per_chunk` names, of which `verbatim_per_chunk` are in the text."""
    results = {}
    for c in chunks:
        cid = point_id(c.doc_id, c.chunk_index)
        if cid in failures:
            continue
        names = [f"word{i}" for i in range(verbatim_per_chunk)]
        names += [f"absent{i}" for i in range(names_per_chunk - verbatim_per_chunk)]
        results[cid] = Extraction([Entity(n, "other", "") for n in names])
    return ExtractionRun(results, failures, Usage())


def _chunks(n):
    return [Chunk("d", i, " ".join(f"word{j}" for j in range(10))) for i in range(n)]


def test_prompt_check_thresholds():
    chunks = _chunks(20)
    failures = {point_id("d", 0): "bad_json", point_id("d", 1): "length"}
    run = _run(chunks, failures, 10, 9)  # 18 parsed chunks, 9 of 10 names verbatim
    c = prompt_check(run, chunks)
    assert c.valid_json == 0.95 and c.length_stops == 0.05 and c.verbatim_names == 0.9
    assert c.passed is False  # length stops must be strictly under 5%


def test_prompt_check_passes_clean_run():
    chunks = _chunks(20)
    assert prompt_check(_run(chunks, {}, 3, 3), chunks).passed
    assert prompt_check(_run(chunks, {}, 3, 2), chunks).passed is False  # 67% verbatim
    assert prompt_check(_run(chunks, {}, 0, 0), chunks).verbatim_names == 0.0


async def test_measure_reports_per_chunk_numbers(tmp_path):
    chunks = [Chunk("d", i, f"passage {i}") for i in range(4)]
    triangle = extraction_json(
        ["A", "B", "C"], [("A", "B", "x", "k"), ("B", "C", "y", "k"), ("A", "C", "z", "k")]
    )
    report = json.dumps({"title": "t", "summary": "s", "findings": [], "rating": 5})

    def reply(messages):
        return report if messages[0]["content"].startswith("You write a report") else triangle

    got = await measure(FakeLLM(reply), DiskCache(tmp_path), chunks)
    assert got["extract_tokens_per_chunk"] == 15 and got["extract_calls"] == 4
    assert got["reports"] == 1 and got["reports_per_chunk"] == 0.25
    assert got["tokens_per_report"] == 15 and got["report_error"] is None
    assert got["check"]["passed"] is False  # "A" is not in "passage 0"
    assert len(got["samples"]) == 4
    again = await measure(FakeLLM(reply), DiskCache(tmp_path), chunks)
    assert again["extract_calls"] == 0 and again["extract_tokens_per_chunk"] is None


async def test_measure_counts_failed_reports(tmp_path):
    chunks = [Chunk("d", 0, "A B C")]
    triangle = extraction_json(["A", "B", "C"], [("A", "B", "x", "k"), ("B", "C", "y", "k")])

    def reply(messages):
        return "nope" if messages[0]["content"].startswith("You write a report") else triangle

    got = await measure(FakeLLM(reply), DiskCache(tmp_path), chunks)
    assert "1 of 1 community reports failed (bad_report 1)" in got["report_error"]
    assert got["tokens_per_report"] == 15  # the failed call's tokens still count
    assert got["check"]["passed"] is True


def test_sample_chunks_is_seeded():
    corpus = {f"d{i}": (None, f"text {i}") for i in range(80)}
    assert sample_chunks(corpus, 50) == sample_chunks(corpus, 50)
    assert len(sample_chunks(corpus, 50)) == 50 and len(sample_chunks(corpus, 500)) == 80


async def test_cli_tvpl_fail_exits_one(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(graph_measure, "RESULTS", tmp_path)
    monkeypatch.setattr(graph_measure, "corpus_for", lambda d: {"d": (None, "passage")})
    llm = FakeLLM(lambda m: "not json")
    llm.budget = None
    monkeypatch.setattr(graph_measure.OpenAIChat, "from_env", classmethod(lambda cls, **kw: llm))
    assert await graph_measure.main(["--dataset", "tvpl", "--max-tokens", "9"]) == 1
    assert await graph_measure.main(["--dataset", "scifact", "--max-tokens", "9"]) == 0
    assert (
        json.loads((tmp_path / "graph_measure_tvpl.json").read_text())["check"]["passed"] is False
    )
