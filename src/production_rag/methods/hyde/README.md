<div align="center">

# HyDE

**Search with a hypothetical answer instead of the question.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/hyde.svg" alt="An LLM writes a short passage that would answer the question, the passage is embedded for dense search only, and the question and passage results can be merged by best score." width="100%"></p>

| | |
|---|---|
| **Stage** | Query rewrite |
| **Extra** | `local-models` |
| **LLM** | at query time (`OPENAI_API_KEY`) |
| **Eval variants** | `hyde_passage`, `hyde_passage_query` |
| **Compare with** | [`multi_query`](../multi_query/README.md): one hypothetical answer passage replaces the question, instead of several rephrasings of it |
| **Headline** | On TVPL, `hyde_passage_query` is +0.018 nDCG@10 over `hybrid_weighted_rrf`; on SciFact neither row beats it |

## When to use
- Questions are short or phrased very differently from the documents, so the question's own vector sits far from the passages that answer it.

## When not to
- Hybrid retrieval already finds the answer, or the model does not know the domain: an invented passage with wrong facts pulls the search the wrong way.

## How it works
A question and the passage that answers it often look different: the question is short and asks, the passage is longer and states. HyDE closes that gap on the query side. Instead of embedding the question, it embeds a guess at the answer, which sits closer to real answer passages in vector space.

### Hypothetical passage
- The LLM writes a two to four sentence passage that a reference document would contain to answer the question, stated plainly, with no hedging, in the language of the question. The output is capped at 256 tokens.
- The passage does not need to be correct. It only needs to use the vocabulary and shape of a real answer; the search then finds the real passage near it. This is also the main risk: if the model does not know the domain, a confident wrong passage pulls the search toward the wrong documents.
- If the LLM output is unusable (not valid, cut at the cap, or the call fails), the original question is searched instead, so a query never goes without results.

### Dense-only search
- The passage is searched on the dense vectors only. It matches by meaning, not by exact words, so the keyword (sparse) leg is skipped.
- The choice applies to the whole query list: when the question is searched alongside the passage, the question is dense-only too, so this method gives up the keyword leg of `hybrid_weighted_rrf` for every query.

### Query sets
- `hyde_passage`: the passage replaces the question.
- `hyde_passage_query`: the question and the passage each retrieve on their own, and each chunk is kept once with its best score, as in [`multi_query`](../multi_query/README.md). Keeping the question protects against a passage that drifts off topic, at the cost of one more search.

Source: Gao et al., [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496) (2022). Own prompt, reimplemented from the paper.

Code: [`generate.py`](generate.py), [`pipeline.py`](pipeline.py).

## Run

```bash
OPENAI_API_KEY=... uv run --extra local-models python -m production_rag.methods.hyde.example
```

Without a key the example searches the question and says so.

## Results
Run 2026-11-13, `gpt-5.4-nano`, one run per dataset with all the LLM query rows together (318,658 tokens on SciFact, 1,280,815 on TVPL). The same baseline moved by about 0.002 nDCG@10 between two runs with no code change, so smaller differences are noise. Full tables: [SciFact](../../../../results/query_side_scifact.md), [TVPL](../../../../results/query_side_tvpl.md).

SciFact (300 queries):

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| `dense` | 0.876 | 0.970 | 0.730 | 0.762 | 134 | 451 |
| `hybrid_weighted_rrf` | 0.888 | 0.977 | 0.739 | 0.770 | 148 | 209 |
| `hyde_passage` | 0.903 | 0.973 | 0.724 | 0.764 | 1447 | 4168 |
| `hyde_passage_query` | 0.894 | 0.970 | 0.725 | 0.762 | 1437 | 2776 |

TVPL (1000 queries, Vietnamese legal):

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|
| `dense` | 0.921 | 0.985 | 0.797 | 0.818 | 64 | 88 |
| `hybrid_weighted_rrf` | 0.919 | 0.978 | 0.784 | 0.808 | 68 | 78 |
| `hyde_passage` | 0.925 | 0.987 | 0.782 | 0.809 | 1805 | 2359 |
| `hyde_passage_query` | 0.935 | 0.990 | 0.802 | 0.826 | 1836 | 2383 |

On TVPL, `hyde_passage_query` is the best row, +0.018 nDCG@10 over `hybrid_weighted_rrf`. On SciFact neither HyDE row beats `hybrid_weighted_rrf`. Both add an LLM call, about 1.4 to 1.8 s at p50.
