<div align="center">

# Query decomposition

**One search per part of the question.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/query_decomposition.svg" alt="An LLM splits the question into up to 3 sub-questions, each is searched on its own, and each chunk is kept once with its best score." width="100%"></p>

| | |
|---|---|
| **Stage** | Query rewrite |
| **Extra** | `local-models` |
| **LLM** | at query time (`OPENAI_API_KEY`) |
| **Eval variants** | `query_decomposition` |
| **Compare with** | [`multi_query`](../multi_query/README.md): the sub-questions cover different parts of the question, not the same question reworded |
| **Headline** | Ties `hybrid_weighted_rrf` on SciFact; 0.022 nDCG@10 below it on TVPL |

## When to use
- A question asks for several things at once ("who wrote it and when was it built"), and no single passage answers all of them.

## When not to
- A question with one part: the LLM returns it as the only sub-question and the search is the same as plain search, plus one LLM call.

## How it works
A question that asks for several things at once has one vector that sits between the passages that answer each part, close to none of them. Query decomposition splits it into sub-questions, one per independent part, so each part gets a search aimed at its own passage.

### Split into sub-questions
- The LLM splits the question into at most 3 sub-questions, each answerable by a different passage and each making sense on its own, in the language of the question, without answering them. The output is capped at 256 tokens.
- A question with one part comes back as the only sub-question, so a simple question costs one LLM call and is otherwise searched as is.
- Duplicate sub-questions (ignoring case) are dropped. If the output is unusable (not valid, cut at the cap, or the call fails) or the list is empty, the original question is searched instead.

### Search the sub-questions only
- Each sub-question retrieves on its own with the base search (default `hybrid_weighted_rrf`), and each chunk is kept once with its best score. This is the [`multi_query`](../multi_query/README.md) search.
- Unlike `multi_query` and `step_back`, the original question is not added to the search. Each part gets a clean query, but a passage that answers the whole question in one place is only found if a sub-question also matches it.
- All parts share one top k, so a part whose passages score higher can take most of the slots.

### Rerank against the whole question
With a reranking base, the original question should be given as the rerank question. Otherwise the merged pool is scored against the first sub-question, and passages for the other parts rank low.

Source: Khot et al., [Decomposed Prompting: A Modular Approach for Solving Complex Tasks](https://arxiv.org/abs/2210.02406) (2022). Own prompt, reimplemented from the paper.

Code: [`generate.py`](generate.py), [`pipeline.py`](pipeline.py).

## Run

```bash
OPENAI_API_KEY=... uv run --extra local-models python -m production_rag.methods.query_decomposition.example
```

Without a key the example searches the question as is and says so.

## Results
Run 2026-11-13, `gpt-5.4-nano`. The same baseline moved by about 0.002 nDCG@10 between two runs with no code change, so smaller differences are noise. SciFact rows come from a separate rerun ([table](../../../../results/query_decomposition_scifact.md), 73,271 tokens), because 4 queries failed on an overloaded Qdrant in the combined run. TVPL rows come from the combined query-side run ([table](../../../../results/query_side_tvpl.md), 1,280,815 tokens for all LLM rows).

| Method | SciFact ndcg@10 | SciFact recall@10 | TVPL ndcg@10 | TVPL recall@10 | p50 ms (SciFact / TVPL) |
|---|---|---|---|---|---|
| `hybrid_weighted_rrf` | 0.769 | 0.888 | 0.808 | 0.919 | 67 / 68 |
| `query_decomposition` | 0.770 | 0.892 | 0.786 | 0.906 | 1396 / 1641 |

On SciFact it ties `hybrid_weighted_rrf`. On TVPL it is 0.022 nDCG@10 below it.
