<div align="center">

# LLM rerank

**Retrieve 20 candidates, have an LLM score each one, keep the best 5.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/llm_rerank.svg" alt="Dense retrieval returns 20 candidate passages, an LLM scores each passage from 0 to 10, and the passages are sorted by score and cut to the top 5." width="100%"></p>

| | |
|---|---|
| **Stage** | Rerank |
| **Extra** | `local-models` |
| **LLM** | at query time (`OPENAI_API_KEY`) |
| **Eval variants** | retrieval eval `llm_rerank` (`core/eval/run_llm.py`), next to `naive_rag` |
| **Compare with** | [`rerank`](../rerank/README.md): that one scores with a local cross-encoder, this one asks an LLM |
| **Headline** | nDCG@10 0.768 / 0.849 against `naive_rag` 0.751 / 0.815 (SciFact / TVPL), at about 1.9 s per query |

## When to use
- A cheap first-stage search puts the right passage in the top 20 but not in the top 5, and one LLM call per query is affordable.

## When not to
- Latency or cost per query matters more than ranking quality: a local cross-encoder (`rerank`) adds no LLM call.
- The first stage already ranks the right passage near the top.

## How it works
The same two-stage idea as [`rerank`](../rerank/README.md): a cheap search finds candidates, a stronger judge orders them. Here the judge is a general-purpose LLM instead of a trained reranker, so it needs no model trained on your domain, at the cost of one LLM call per query.

### Candidate retrieval
Candidates are the top 20 of [`naive_rag`](../naive_rag/README.md): fixed 800-character chunks, dense search. Twenty is a trade-off between giving the LLM enough room to promote a passage the search ranked too low and keeping the prompt short: every candidate is read in full by the LLM, and anything outside the 20 is lost for good, which is why recall@100 drops (see Results).

### One scoring call for all candidates
The question and all 20 passages, numbered, go to the LLM in a single call, and the model replies with a score from 0 to 10 for every passage. The prompt anchors the scale: 0 means unrelated or only sharing keywords with the question, 10 means the passage answers it, and the model must judge from the passage text only. Scoring every passage in one call keeps the cost to one round trip per query, about 5,800 tokens at most (20 passages of up to 250 tokens, the instructions, and a reply capped at 512 tokens). Seeing all candidates together also lets the model compare them, though each still gets its own absolute score.

### Sort and cut to k
The passages are sorted by score and the first `k` (default 5) are kept. Passages with the same score keep their search order, so on a coarse 0 to 10 scale the first stage still breaks ties. The score is the model's own judgement, not a calibrated probability; it is only used to sort, never as a threshold.

### Strict reply check and fallback
The reply is used only if it is a complete, valid scoring: every passage scored exactly once, ids and scores in range, and the reply not cut off at the token cap. Anything else, including a failed call, returns the passages in their search order, which is the same top `k` `naive_rag` would give, and the result is marked as an unusable reply. A partial scoring is not trusted, because sorting a list where some passages have no score would rank them arbitrarily. Running out of the token budget is not treated as a bad reply: it stops the request. The search deadline covers only the first-stage search, not the LLM call.

Code: [`rerank.py`](rerank.py), [`pipeline.py`](pipeline.py).

## Run

```bash
uv run --extra local-models python -m production_rag.methods.llm_rerank.example
```

Without `OPENAI_API_KEY` the example prints the search results and stops.

## Results

300 SciFact claims against 5,183 abstracts and 1,000 TVPL questions against 10,576 documents, `gpt-5.4-nano`, run 2026-11-22, one run each, no failed query. Full tables: [`results/scifact_llm.md`](../../../../results/scifact_llm.md), [`results/tvpl_llm.md`](../../../../results/tvpl_llm.md). Latency is in-process on CPU and includes the LLM call.

| Method | SciFact nDCG@10 | TVPL nDCG@10 | p50 (SciFact / TVPL) | Tokens (SciFact / TVPL) |
|---|---|---|---|---|
| `naive_rag` | 0.751 | 0.815 | 81 / 82 ms | 0 |
| `llm_rerank` | 0.768 | 0.849 | 1,955 / 1,892 ms | 941,593 / 4,099,748 |

### Notes

- recall@10 is 0.877 against 0.875 on SciFact and 0.928 against 0.917 on TVPL; MRR@10 is 0.736 against 0.715 and 0.835 against 0.794. The gain is in the order of the top results, not in what is found.
- recall@100 is lower (0.883 against 0.962, 0.938 against 0.977) because only the 20 candidates come back, so a document outside the top 20 is lost.
- Each dataset was run once. The SciFact difference of 0.017 nDCG@10 may be noise; run-to-run spread was not measured.
- The LLM call dominates latency: about 1.9 s per query against 80 ms for `naive_rag`.
