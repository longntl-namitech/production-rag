import json

import pytest

from production_rag.core.eval import datasets
from production_rag.core.eval.datasets import (
    load_answer_dataset,
    load_dataset,
    twowiki_doc_id,
    twowiki_parse,
)


def _row(qid, question, answer, context, support):
    return {
        "_id": qid,
        "type": "compositional",
        "question": question,
        "answer": answer,
        "context": json.dumps(context),
        "supporting_facts": json.dumps(support),
        "evidences": "[]",
    }


ROW_A = _row(
    "a",
    "When was the director of Film X born?",
    "1990",
    [
        ["Film X", ["Film X is a film.", "It was directed by Y."]],
        ["Director Y", ["Y was born in 1990."]],
    ],
    [["Film X", 1], ["Director Y", 0]],
)
ROW_B = _row(
    "b",
    "Who directed Film Z?",
    "Y",
    [["Film Z", ["Film Z is by Y."]], ["Director Y", ["Y was born in 1990."]]],
    [["Film Z", 0]],
)


def test_twowiki_parse_builds_corpus_qrels_and_answers():
    corpus, questions, qrels, gold = twowiki_parse([ROW_A, ROW_B])
    assert len(corpus) == 3  # shared paragraph counted once
    assert qrels["2w-qa"] == {twowiki_doc_id("Film X"): 1, twowiki_doc_id("Director Y"): 1}
    assert gold["2w-qa"] == "1990"
    assert questions["2w-qb"] == "Who directed Film Z?"
    assert corpus[twowiki_doc_id("Film X")] == ("Film X", "Film X is a film. It was directed by Y.")


def test_twowiki_doc_id_is_stable():
    assert twowiki_doc_id("Film X") == twowiki_doc_id("Film X") != twowiki_doc_id("Film Z")
    assert twowiki_doc_id("Film X").startswith("2w-")


def test_twowiki_dataset_name_carries_sample(monkeypatch):
    monkeypatch.setattr(datasets, "_twowiki_rows", lambda: [ROW_A, ROW_B])
    ds = load_dataset("2wiki", 2)
    assert ds.name == "2wiki-q2" and len(ds.corpus) == 3
    one = load_dataset("2wiki", 1)
    assert one.name == "2wiki-q1" and len(one.corpus) == 2  # only the sampled contexts


def test_twowiki_answer_dataset_has_gold_docs(monkeypatch):
    monkeypatch.setattr(datasets, "_twowiki_rows", lambda: [ROW_A, ROW_B])
    ds = load_answer_dataset("2wiki", 2)
    assert ds.gold_docs["2w-qb"] == {twowiki_doc_id("Film Z")}
    assert set(ds.gold) == set(ds.questions) == set(ds.gold_docs)


@pytest.mark.integration
def test_twowiki_loads_from_hub():
    ds = load_dataset("2wiki", 5)
    assert len(ds.queries) == 5 and all(ds.qrels[q] for q in ds.queries)
    assert all(d in ds.corpus for q in ds.queries for d in ds.qrels[q])
