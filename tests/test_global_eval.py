import json

import pytest
from fakes import FakeLLM

from production_rag.core.eval import global_eval
from production_rag.core.eval.global_eval import (
    CRITERIA,
    PERSONAS,
    TASKS,
    ensure_questions,
    estimate,
    global_table,
    judge_debiased,
    parse_args,
    parse_questions,
    tally,
)
from production_rag.core.llm import Usage


def _questions(personas=PERSONAS, tasks=TASKS, question="what are the main themes?"):
    return {
        "personas": [
            {
                "persona": f"p{p}",
                "tasks": [{"task": f"t{t}", "question": question} for t in range(tasks)],
            }
            for p in range(personas)
        ]
    }


def test_parse_questions_needs_five_by_five():
    got = parse_questions(_questions())
    assert len(got) == 25 and got[0] == {
        "persona": "p0",
        "task": "t0",
        "question": "what are the main themes?",
    }
    assert parse_questions(_questions(tasks=4)) is None
    assert parse_questions(_questions(personas=6)) is None
    assert parse_questions(_questions(question="  ")) is None
    assert parse_questions({"personas": ["x"] * 5}) is None


@pytest.mark.parametrize(
    ("first", "second", "want"),
    [("A", "B", "win"), ("B", "A", "loss"), ("A", "A", "tie"), ("tie", "B", "tie")],
)
async def test_judge_debiased_combines_orders(first, second, want):
    replies = iter([first, second])

    def reply(messages):
        label = next(replies)
        return json.dumps({c: label for c in CRITERIA})

    llm = FakeLLM(reply)
    verdict, usage = await judge_debiased(llm, "q", "SYSTEM", "BASE")
    a1 = llm.calls[0][-1]["content"].split("<answer_A>\n")[1]
    a2 = llm.calls[1][-1]["content"].split("<answer_A>\n")[1]
    assert a1.startswith("SYSTEM") and a2.startswith("BASE")  # system is A, then B
    assert verdict == {c: want for c in CRITERIA}
    assert usage == Usage(20, 10)


async def test_judge_debiased_unusable_is_none():
    verdict, usage = await judge_debiased(
        FakeLLM(lambda m: '{"comprehensiveness": "A"}'), "q", "a", "b"
    )
    assert verdict is None and usage == Usage(20, 10)


def test_tally_reports_trials_and_variance():
    t = tally([[{c: "win" for c in CRITERIA}] * 3, [{c: "tie" for c in CRITERIA}] * 3])
    c = t["comprehensiveness"]
    assert c["wins"] == [3, 0] and c["ties"] == [0, 3] and c["losses"] == [0, 0]
    assert c["win_variance"] == 2.25 and c["mean_wins"] == 1.5
    assert tally([[None, {k: "loss" for k in CRITERIA}]])["diversity"]["judge_failed"] == [1]


async def test_ensure_questions_reuses_saved_file(tmp_path):
    path = tmp_path / "q.json"

    def reply(messages):
        if messages[0]["content"].startswith("Describe"):
            return "a corpus about law"
        return json.dumps(_questions())

    llm = FakeLLM(reply)
    first = await ensure_questions(llm, "vi_legal", ["chunk"], path)
    assert len(first) == 25 and len(llm.calls) == 2
    again = await ensure_questions(llm, "vi_legal", ["chunk"], path)
    assert again == first and len(llm.calls) == 2
    assert json.loads(path.read_text())["summary"] == "a corpus about law"


async def test_ensure_questions_unusable_writes_nothing(tmp_path):
    path = tmp_path / "q.json"

    def reply(messages):
        return "summary" if messages[0]["content"].startswith("Describe") else "nope"

    with pytest.raises(SystemExit, match="unusable"):
        await ensure_questions(FakeLLM(reply), "vi_legal", ["chunk"], path)
    assert not path.exists()


def test_global_table_has_both_lengths():
    results = {
        "drift": {
            "tally": tally([[{c: "win" for c in CRITERIA}] * 2]),
            "length": {"system": 1200, "baseline": 800},
        }
    }
    lines = global_table(results).splitlines()
    assert lines[0].startswith("| System | Comprehensiveness | Diversity |")
    assert (
        lines[2]
        == "| `drift` vs `naive_rag` | 2 / 0 / 0 | 2 / 0 / 0 | 2 / 0 / 0 | 2 / 0 / 0 | 1200 | 800 |"
    )


def test_estimate_grows_with_trials_and_systems(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # empty extraction cache
    corpus = {f"d{i}": (None, f"text {i} " * 30) for i in range(5)}
    one = estimate(["raptor"], ["chunk"], corpus, trials=1)
    two = estimate(["raptor"], ["chunk"], corpus, trials=2)
    assert two[0] - one[0] == 25 * 2 and two[1] > one[1]
    assert estimate(["raptor", "drift"], ["chunk"], corpus)[1] > two[1]


def test_parse_args_defaults_and_budget():
    args = parse_args(["--dataset", "mini_wiki", "--estimate-only"])
    assert args.systems == list(global_eval.SYSTEMS) and args.sample_docs == 500
    with pytest.raises(SystemExit):
        parse_args(["--dataset", "mini_wiki"])


@pytest.fixture
def cli(deps, monkeypatch, tmp_path):
    from production_rag.core.eval.datasets import AnswerDataset
    from production_rag.core.eval.graph_arms import GraphMethod
    from production_rag.core.graph.base import Retrieval, context_row
    from production_rag.core.models import SpecResult

    ds = AnswerDataset(
        "mini_wiki",
        corpus={"w1": (None, "solar panels on roofs"), "w2": (None, "wind turbines offshore")},
        questions={"q1": "x"},
        gold={"q1": "y"},
    )
    indexed = []

    async def index(deps, llm, corpus, collection):
        indexed.append(collection)
        return Usage()

    async def retrieve(question, collection, deps, llm, k):
        result = SpecResult(status="ok", rows=[], elapsed_ms=0)
        return Retrieval(result, Usage(1, 1), [context_row("point 1", "GRAPH-CONTEXT")])

    fake = GraphMethod("fake_sys", index, retrieve, lambda q: 0, 0, (), True)
    monkeypatch.setitem(global_eval.GRAPH_METHODS, "fake_sys", fake)
    monkeypatch.setattr(global_eval, "build_deps", lambda settings: deps)
    monkeypatch.setattr(global_eval, "load_answer_dataset", lambda name, sample: ds)
    monkeypatch.setattr(global_eval, "RESULTS", tmp_path)

    def reply(messages):
        system = messages[0]["content"]
        if system.startswith("Describe"):
            return "corpus summary"
        if system.startswith("From the description"):
            return json.dumps(_questions())
        if system.startswith("Compare"):
            a = messages[-1]["content"].split("<answer_A>\n")[1]
            label = "A" if a.startswith("GRAPH") else "B"  # always prefers the graph answer
            return json.dumps({c: label for c in CRITERIA})
        passages = messages[-1]["content"]
        return "GRAPH answer" if "GRAPH-CONTEXT" in passages else "plain answer"

    llm = FakeLLM(reply)
    llm.budget = None
    monkeypatch.setattr(global_eval.OpenAIChat, "from_env", classmethod(lambda cls, **kw: llm))
    return tmp_path, indexed, llm


async def test_cli_run_writes_table_and_judges_both_orders(cli):
    out, indexed, llm = cli
    code = await global_eval.main(
        ["--dataset", "mini_wiki", "--systems", "fake_sys", "--trials", "2", "--max-tokens", "9"]
    )
    assert code == 0 and indexed == ["answer-mini_wiki-s500q1-r800"]
    run = json.loads((out / "graph_global_mini_wiki.json").read_text())
    t = run["results"]["fake_sys"]["tally"]
    assert t["comprehensiveness"]["wins"] == [25, 25]
    assert run["results"]["fake_sys"]["length"] == {"system": 12, "baseline": 12}
    assert (
        "| `fake_sys` vs `naive_rag` | 25 / 0 / 0 |"
        in (out / "graph_global_mini_wiki.md").read_text()
    )
    assert (out / "graph_global_questions_mini_wiki.json").exists()
    # 2 question calls + 25 x 2 answers + 25 x 2 trials x 2 orders
    assert len(llm.calls) == 2 + 50 + 100


async def test_cli_estimate_only_makes_no_call(cli, capsys):
    out, indexed, llm = cli
    code = await global_eval.main(
        ["--dataset", "mini_wiki", "--systems", "fake_sys", "--estimate-only"]
    )
    assert code == 0 and llm.calls == [] and indexed == []
    assert "estimate: questions=25 systems=1 trials=2" in capsys.readouterr().out
