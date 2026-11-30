"""Global (corpus-level) questions: graph systems against `naive_rag`, pairwise LLM judge.

    docker compose up -d qdrant
    uv run --extra eval --extra local-models --extra graph \
        python -m production_rag.core.eval.global_eval --dataset vi_legal --estimate-only

Questions: one call summarizes a sample of the corpus's chunks, a second proposes 5 personas x
5 tasks with one corpus-level question each (as in the GraphRAG paper). They are saved to
`results/graph_global_questions_<dataset>.json` and reused, so a rerun asks the same questions.

Every system answers with the same prompt and token cap, from its own context (or its chunks).
The judge compares a system's answer with `naive_rag`'s on comprehensiveness, diversity and
empowerment, with directness as a control. Debiasing (Zeng et al., arXiv 2506.06331): both
orders are judged and a disagreement counts as a tie; both answers' lengths are reported; the
judging runs `--trials` times and the variance of the win counts is reported. The questions and
the verdicts both come from an LLM, so the numbers are directional.

The corpus, collection names and index hooks are those of the answer eval, so its indexes are
reused. mini_wiki, which the answer eval refuses, uses a random 500-document sample.
"""

import argparse
import asyncio
import json
import math
import random
import sys
from datetime import date
from pathlib import Path
from typing import Any

from production_rag.core.chunking import chunk_documents
from production_rag.core.config import Settings
from production_rag.core.deps import Deps, build_deps, warm_up
from production_rag.core.eval.answer import (
    CONTEXT_SECTION_CHARS,
    CONTEXT_SECTIONS,
    collection_names,
    sample_answer_corpus,
)
from production_rag.core.eval.datasets import DEFAULT_SAMPLE, load_answer_dataset
from production_rag.core.eval.graph_arms import GRAPH_METHODS, estimate_index
from production_rag.core.eval.judge import format_passages
from production_rag.core.graph.base import CHUNK_CHARS, gather_all, prompt_tokens
from production_rag.core.llm import BudgetExceeded, MissingAPIKey, OpenAIChat, TokenBudget, Usage
from production_rag.core.query_llm import ask
from production_rag.methods.naive_rag import pipeline as naive_rag

RESULTS = Path("results")
SYSTEMS = ("graphrag_global", "drift", "raptor", "lightrag_global")
BASELINE = "naive_rag"
CRITERIA = ("comprehensiveness", "diversity", "empowerment", "directness")  # directness: control
SUMMARY_CHUNKS = 30
PERSONAS = 5
TASKS = 5
GLOBAL_K = 10
GLOBAL_ANSWER_MAX_TOKENS = 1024
PAIR_JUDGE_MAX_TOKENS = 300
SUMMARY_MAX_TOKENS = 600
QUESTIONS_MAX_TOKENS = 4000
TRIALS = 2
SEED = 13
SAMPLE_DOCS = 500

GLOBAL_SYSTEM_PROMPT = """You answer a question about a whole collection of documents using only
the numbered passages provided.
- Use nothing but the passages. Do not rely on outside knowledge.
- Cover the collection broadly: bring together the themes, facts and viewpoints the passages
  give, not only the first one that fits.
- Answer in the language of the question. Do not cite passage numbers."""

_SUMMARY_SYSTEM = """Describe what this collection of documents is about, from the sample of
passages below: its subject, the kinds of documents and the main themes. One paragraph, in the
language of the passages."""

_QUESTIONS_SYSTEM = f"""From the description of a document collection, imagine {PERSONAS} users
(personas) who would use it, and for each user {TASKS} tasks they would do with it. For each
task, write one question that needs an understanding of the whole collection, not one fact from
one document. Write in the language of the description. Reply with JSON only, matching the
schema."""

_PAIR_SYSTEM = """Compare two answers to the same question about a document collection.
For each criterion, say which answer is better ("A" or "B"), or "tie":
- comprehensiveness: how much detail it gives to cover all aspects of the question.
- diversity: how varied and rich its perspectives and insights are.
- empowerment: how well it helps the reader understand the topic and make informed judgments.
- directness: how specifically and clearly it addresses the question.
Do not let the length or the order of the answers decide. Reply with JSON only."""


def _obj(properties: dict) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


_STR = {"type": "string"}
QUESTION_SCHEMA = {
    "name": "global_questions",
    "strict": True,
    "schema": _obj(
        {
            "personas": {
                "type": "array",
                "items": _obj(
                    {
                        "persona": _STR,
                        "tasks": {"type": "array", "items": _obj({"task": _STR, "question": _STR})},
                    }
                ),
            }
        }
    ),
}
PAIR_SCHEMA = {
    "name": "pairwise",
    "strict": True,
    "schema": _obj({c: {"type": "string", "enum": ["A", "B", "tie"]} for c in CRITERIA}),
}


def summary_messages(chunks: list[str]) -> list[dict[str, str]]:
    body = "\n\n".join(f"<passage>\n{c}\n</passage>" for c in chunks)
    return [{"role": "system", "content": _SUMMARY_SYSTEM}, {"role": "user", "content": body}]


def question_messages(summary: str) -> list[dict[str, str]]:
    user = f"<description>\n{summary}\n</description>"
    return [{"role": "system", "content": _QUESTIONS_SYSTEM}, {"role": "user", "content": user}]


def parse_questions(data: Any) -> list[dict] | None:
    """Exactly PERSONAS personas of TASKS tasks each, every question non-empty; else None."""
    personas = data.get("personas") if isinstance(data, dict) else None
    if not isinstance(personas, list) or len(personas) != PERSONAS:
        return None
    out = []
    for p in personas:
        if not isinstance(p, dict) or not isinstance(p.get("persona"), str):
            return None
        tasks = p.get("tasks")
        if not isinstance(tasks, list) or len(tasks) != TASKS:
            return None
        for t in tasks:
            if not isinstance(t, dict) or not all(
                isinstance(t.get(k), str) for k in ("task", "question")
            ):
                return None
            if not t["question"].strip():
                return None
            out.append(
                {"persona": p["persona"], "task": t["task"], "question": t["question"].strip()}
            )
    return out


async def ensure_questions(llm, dataset: str, chunks: list[str], path: Path) -> list[dict]:
    """The saved questions, or 2 calls and a new file. An unusable reply writes nothing."""
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved["questions"]
    except (OSError, ValueError, KeyError):
        pass
    out = await llm.complete(summary_messages(chunks), max_tokens=SUMMARY_MAX_TOKENS)
    if out.finish_reason == "length" or not out.text.strip():
        raise SystemExit(f"the corpus summary for {dataset} was unusable: no questions written")
    questions, _ = await ask(
        llm,
        question_messages(out.text.strip()),
        schema=QUESTION_SCHEMA,
        max_tokens=QUESTIONS_MAX_TOKENS,
        parse=parse_questions,
    )
    if questions is None:
        raise SystemExit(f"the question reply for {dataset} was unusable: no questions written")
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"dataset": dataset, "summary": out.text.strip(), "questions": questions}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return questions


def answer_messages(question: str, passages: str) -> list[dict[str, str]]:
    user = f"Passages:\n\n{passages}\n\nQuestion: {question}"
    return [{"role": "system", "content": GLOBAL_SYSTEM_PROMPT}, {"role": "user", "content": user}]


async def answer(
    system: str, question: str, collection: str, graph_collection: str, deps: Deps, llm
) -> tuple[str, Usage]:
    """`naive_rag`'s top GLOBAL_K chunks, or the graph method's context (or its chunks)."""
    usage = Usage()
    if system == BASELINE:
        result = await naive_rag.search(question, collection, deps, k=GLOBAL_K)
        rows = result.rows
    else:
        got = await GRAPH_METHODS[system].retrieve(question, graph_collection, deps, llm, GLOBAL_K)
        rows, usage = got.context or got.result.rows, got.usage
    out = await llm.complete(
        answer_messages(question, format_passages(rows)), max_tokens=GLOBAL_ANSWER_MAX_TOKENS
    )
    return out.text.strip(), usage + out.usage


def pair_messages(question: str, a: str, b: str) -> list[dict[str, str]]:
    user = f"Question: {question}\n\n<answer_A>\n{a}\n</answer_A>\n\n<answer_B>\n{b}\n</answer_B>"
    return [{"role": "system", "content": _PAIR_SYSTEM}, {"role": "user", "content": user}]


def _parse_pair(data: Any) -> dict[str, str] | None:
    if not isinstance(data, dict) or not all(data.get(c) in ("A", "B", "tie") for c in CRITERIA):
        return None
    return {c: data[c] for c in CRITERIA}


async def judge_debiased(
    llm, question: str, system_answer: str, base_answer: str
) -> tuple[dict[str, str] | None, Usage]:
    """win / tie / loss per criterion: a win or loss needs both orders to agree."""

    async def one(a: str, b: str):
        return await ask(
            llm,
            pair_messages(question, a, b),
            schema=PAIR_SCHEMA,
            max_tokens=PAIR_JUDGE_MAX_TOKENS,
            parse=_parse_pair,
        )

    (first, u1), (second, u2) = await gather_all(
        [one(system_answer, base_answer), one(base_answer, system_answer)]
    )
    if first is None or second is None:
        return None, u1 + u2
    verdict = {}
    for c in CRITERIA:
        system_wins = (first[c], second[c]) == ("A", "B")
        base_wins = (first[c], second[c]) == ("B", "A")
        verdict[c] = "win" if system_wins else "loss" if base_wins else "tie"
    return verdict, u1 + u2


def _variance(values: list[int]) -> float:
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def tally(verdicts: list[list[dict[str, str] | None]]) -> dict[str, dict]:
    """`verdicts[trial][question]`; counts per trial, their mean and the variance of wins."""
    out: dict[str, dict] = {}
    for c in CRITERIA:
        counts = {
            key: [sum(v is not None and v[c] == label for v in trial) for trial in verdicts]
            for key, label in (("wins", "win"), ("ties", "tie"), ("losses", "loss"))
        }
        out[c] = {
            **counts,
            **{f"mean_{k}": round(sum(v) / len(v), 2) for k, v in counts.items()},
            "win_variance": round(_variance(counts["wins"]), 4),
            "judge_failed": [sum(v is None for v in trial) for trial in verdicts],
        }
    return out


def global_table(results: dict) -> str:
    """One row per system vs naive_rag: mean W / T / L over trials, and both mean lengths."""
    head = "| System | " + " | ".join(c.capitalize() for c in CRITERIA)
    head += " | Length (chars) | naive_rag length |"
    lines = [head, "|---" * (len(CRITERIA) + 3) + "|"]
    for system, r in results.items():
        t = r["tally"]
        cells = [
            f"{t[c]['mean_wins']:g} / {t[c]['mean_ties']:g} / {t[c]['mean_losses']:g}"
            for c in CRITERIA
        ]
        cells += [str(r["length"]["system"]), str(r["length"]["baseline"])]
        lines.append(f"| `{system}` vs `{BASELINE}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _mean_len(texts: list[str]) -> int:
    return round(sum(map(len, texts)) / len(texts)) if texts else 0


def _context_tokens(system: str) -> int:
    if system == BASELINE:
        return math.ceil(GLOBAL_K * CHUNK_CHARS / 3)
    return math.ceil(CONTEXT_SECTIONS.get(system, 4) * CONTEXT_SECTION_CHARS / 3)


def estimate(
    systems: list[str], chunks: list[str], corpus, trials: int = TRIALS
) -> tuple[int, int]:
    """Upper bound of calls and tokens for the whole run, with no LLM call."""
    questions = PERSONAS * TASKS
    calls, tokens = estimate_index([GRAPH_METHODS[s] for s in systems], corpus)
    calls += 2
    tokens += prompt_tokens(summary_messages(chunks), SUMMARY_MAX_TOKENS)
    tokens += prompt_tokens(question_messages("x" * SUMMARY_MAX_TOKENS * 3), QUESTIONS_MAX_TOKENS)
    question = "x" * 600  # a long question, about 200 tokens
    for system in [BASELINE, *systems]:
        method = GRAPH_METHODS.get(system)
        per = _context_tokens(system) + prompt_tokens(
            answer_messages(question, ""), GLOBAL_ANSWER_MAX_TOKENS
        )
        per += method.query_tokens(question) if method else 0
        calls += questions * (1 + (method.query_calls if method else 0))
        tokens += questions * per
    answer_chars = GLOBAL_ANSWER_MAX_TOKENS * 3
    judge = prompt_tokens(
        pair_messages(question, "x" * answer_chars, "x" * answer_chars), PAIR_JUDGE_MAX_TOKENS
    )
    calls += questions * len(systems) * 2 * trials
    tokens += questions * len(systems) * 2 * trials * judge
    return calls, tokens


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mini_wiki", "vi_legal"], required=True)
    parser.add_argument("--sample-docs", type=int, default=SAMPLE_DOCS)
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(GRAPH_METHODS))
    parser.add_argument("--trials", type=int, default=TRIALS)
    parser.add_argument("--max-tokens", type=int, help="token cap for the run")
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args(argv)
    args.systems = list(dict.fromkeys(args.systems))
    if args.max_tokens is None and not args.estimate_only:
        parser.error("--max-tokens is required for a run that calls the LLM")
    return args


def summary_chunks(corpus, n: int = SUMMARY_CHUNKS, seed: int = SEED) -> list[str]:
    chunks = chunk_documents(corpus, CHUNK_CHARS, strategy="recursive")
    picked = random.Random(seed).sample(range(len(chunks)), min(n, len(chunks)))
    return [chunks[i].text for i in sorted(picked)]


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    llm = None
    if not args.estimate_only:
        try:
            llm = OpenAIChat.from_env(budget=TokenBudget(args.max_tokens))
        except MissingAPIKey:
            raise SystemExit(
                "set OPENAI_API_KEY to run the global eval, or pass --estimate-only"
            ) from None
    ds = load_answer_dataset(args.dataset, DEFAULT_SAMPLE[args.dataset])
    gold = ds.gold_docs if args.dataset == "vi_legal" else {}
    ds = sample_answer_corpus(ds, args.sample_docs, gold)
    collection, graph_collection = collection_names(
        args.dataset, args.sample_docs, len(ds.questions)
    )
    chunks = summary_chunks(ds.corpus)
    print(f"{len(ds.corpus)} documents, systems: {', '.join(args.systems)}")
    if args.estimate_only:
        calls, tokens = estimate(args.systems, chunks, ds.corpus, args.trials)
        print(
            f"estimate: questions={PERSONAS * TASKS} systems={len(args.systems)} "
            f"trials={args.trials} llm_calls={calls} upper_bound_tokens={tokens}"
        )
        return 0

    deps = build_deps(Settings.from_env())
    await naive_rag.index(deps, collection, ds.corpus)
    await warm_up(deps)
    semaphore = asyncio.Semaphore(args.concurrency)
    try:
        for hook in dict.fromkeys(GRAPH_METHODS[s].index for s in args.systems):
            await hook(deps, llm, ds.corpus, graph_collection)
        path = RESULTS / f"graph_global_questions_{args.dataset}.json"
        questions = [q["question"] for q in await ensure_questions(llm, args.dataset, chunks, path)]

        async def answers_for(question: str) -> dict[str, str]:
            async with semaphore:
                out = {}
                for system in [BASELINE, *args.systems]:
                    out[system], _ = await answer(
                        system, question, collection, graph_collection, deps, llm
                    )
                return out

        answers = await gather_all([answers_for(q) for q in questions])

        async def judged(system: str, i: int):
            async with semaphore:
                verdict, _ = await judge_debiased(
                    llm, questions[i], answers[i][system], answers[i][BASELINE]
                )
                return verdict

        results: dict[str, Any] = {}
        for system in args.systems:
            trials = [
                await gather_all([judged(system, i) for i in range(len(questions))])
                for _ in range(args.trials)
            ]
            results[system] = {
                "tally": tally(trials),
                "length": {
                    "system": _mean_len([a[system] for a in answers]),
                    "baseline": _mean_len([a[BASELINE] for a in answers]),
                },
            }
    except BudgetExceeded as exc:
        raise SystemExit(f"{exc}: no results written") from None

    meta = {
        "kind": "graph_global",
        "dataset": args.dataset,
        "date": date.today().isoformat(),
        "documents": len(ds.corpus),
        "questions": len(questions),
        "trials": args.trials,
        "model": llm.model,
        "tokens": llm.budget.used if llm.budget else None,
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"graph_global_{args.dataset}.json"
    out.write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    table = global_table(results)
    out.with_suffix(".md").write_text(
        f"# Global questions - {args.dataset}\n\n{len(questions)} generated questions, "
        f"{len(ds.corpus)} documents, {args.trials} trials, judge `{llm.model}`, run "
        f"{meta['date']}. Mean wins / ties / losses over trials. Directional: the questions "
        f"and the verdicts both come from an LLM.\n\n{table}\n"
    )
    print(table)
    print(f"tokens: {meta['tokens']}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
