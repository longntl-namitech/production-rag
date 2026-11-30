<div align="center">

# Reranking with a cross-encoder

**Retrieve a wider pool, rescore it, cut back to k.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/rerank.svg" alt="Hybrid RRF retrieves a pool of up to 100 candidates, a cross-encoder rescores them, and the list is cut back to k; the rerank is skipped when little budget is left and the retrieval order is kept on error." width="100%"></p>

| | |
|---|---|
| **Stage** | Rerank |
| **Extra** | `local-models` |
| **LLM** | none |
| **Eval variants** | `hybrid_rrf_rerank` (answer eval: `rerank`) |
| **Headline** | nDCG@10 0.786 to 0.810 on TVPL, 0.755 to 0.660 on SciFact, at about 0.8 to 1 s p50 on CPU |

## When to use
- Precision at the top matters (one answer shown, or few chunks sent to an LLM) and you can spend about a second per query, or have a GPU or a hosted reranker.
- The reranker was trained on data that looks like yours, in your language.

## When not to
- The reranker is out of domain. On SciFact the multilingual mMiniLM cross-encoder makes results worse.
- The deadline is tight. Here it adds ~0.8 to 1 s p50 on CPU for a pool of 100.

## How it works
Reranking is a two-stage search. A fast first stage finds candidates that are probably relevant, and a slower, more precise model decides their order. The first stage only has to get the right passage into the pool; the second stage has to put it on top.

### Wider candidate pool
The first stage is hybrid search: dense and sparse retrieval fused with Reciprocal Rank Fusion. Instead of asking it for `k` results, the pool is widened to four times `k`, capped at 100, and each leg fetches four times the pool before fusion. A wider pool gives the reranker more chances to find a passage the first stage ranked too low, but every extra candidate is one more pair the reranker must score, so the cap bounds the cost. A retrieval score threshold is not applied when reranking, because the reranker replaces the retrieval scores and a threshold on the old scale would no longer mean anything.

### Cross-encoder scoring
A cross-encoder reads the query and one passage together, in one pass of the model, and outputs a relevance score for that pair. This is more precise than the first stage, where the query and the passage are encoded separately and only compared afterwards: the model can see which words of the passage relate to which words of the query. The price is that nothing can be computed ahead of time, so every candidate costs a model call at query time, which is why it only runs on a small pool. The passage is scored as title plus text, the same text the dense and sparse legs indexed. The default model is the multilingual `mmarco-mMiniLMv2-L12-H384-v1`, run locally on CPU; any Cohere-compatible hosted rerank endpoint can be used instead.

### Sort and cut back to k
The pool is sorted by the reranker's score, which replaces the retrieval score, and cut back to `k`. Recall at `k` can only change through what moves into or out of the top `k`; anything the first stage did not put in the pool cannot be recovered.

### Budget guard
Reranking is treated as optional. It is skipped when less than 300 ms of the request budget is left, and when there is only one candidate, since there is nothing to reorder. When it runs, it may use the remaining budget minus a 50 ms safety margin.

### Fallback on error
If the reranker fails or runs past its time, the request still succeeds with the first-stage order, and the result records that the rerank failed. A slow or broken reranker therefore costs precision, never the answer. A missing local model install is the exception: it is a setup error, so it fails the search instead of silently returning the first-stage order.

Code: [`pipeline/rerank_stage.py`](../../core/pipeline/rerank_stage.py), [`rerankers/`](../../core/rerankers/).

## Run

```bash
uv run --extra local-models python -m production_rag.methods.rerank.example
```

## Results
Rescue: the top result was wrong before reranking and is right after. Damage: the reverse. Both are measured against `hybrid_rrf` on the same query.

SciFact:

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms | Rescue | Damage |
|---|---|---|---|---|---|---|---|---|
| `hybrid_rrf` | 0.882 | 0.973 | 0.718 | 0.755 | 23 | 28 |  |  |
| `hybrid_rrf_rerank` | 0.752 | 0.973 | 0.636 | 0.660 | 985 | 1096 | 6.0% | 11.0% |

TVPL (Vietnamese legal):

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms | Rescue | Damage |
|---|---|---|---|---|---|---|---|---|
| `hybrid_rrf` | 0.912 | 0.974 | 0.757 | 0.786 | 26 | 36 |  |  |
| `hybrid_rrf_rerank` | 0.906 | 0.974 | 0.792 | 0.810 | 812 | 1013 | 11.0% | 4.9% |

- On TVPL reranking lifts MRR@10 from 0.757 to 0.792 (rescue 11.0%, damage 4.9%), but dense alone is about as good (0.797) at a fraction of the cost.
- On SciFact it damages more than it rescues (11.0% vs 6.0%) and lowers nDCG@10 from 0.755 to 0.660. The reranker scores title plus text, the same text the other legs indexed.

### Answer quality

Run 2026-11-12, `gpt-5.4-nano`, top 5 passages. Full tables: [mini_wiki](../../../../results/answer_mini_wiki.md), [vi_legal](../../../../results/answer_vi_legal.md).

mini_wiki (150 questions, English):

| Method | Correctness | Faithfulness | Abstained | Retrieval p50 ms | Rewrite p50 ms | Generation p50 ms | RAG tokens / question | Passage tokens (est.) | Failed | Judge failed |
|---|---|---|---|---|---|---|---|---|---|---|
| `naive_rag` | 0.797 | 97.3% | 8.7% | 30 |  | 900 | 633 | 757 | 0 | 0 |
| `rerank` | 0.823 | 96.7% | 8.7% | 137 |  | 821 | 617 | 735 | 0 | 0 |

vi_legal (100 questions, Vietnamese legal):

| Method | Correctness | Faithfulness | Abstained | Retrieval p50 ms | Rewrite p50 ms | Generation p50 ms | RAG tokens / question | Passage tokens (est.) | Failed | Judge failed |
|---|---|---|---|---|---|---|---|---|---|---|
| `naive_rag` | 0.620 | 98.0% | 18.0% | 34 |  | 1224 | 1200 | 1153 | 0 | 0 |
| `rerank` | 0.630 | 96.0% | 15.0% | 156 |  | 1154 | 1193 | 1136 | 0 | 0 |

Answer quality is judged by the same model that writes the answers (`gpt-5.4-nano`), which can flatter its own answers. All methods share the generator and the judge. Abstentions count as incorrect and faithful, so a method that abstains more can score higher on faithfulness. Correctness and faithfulness are averaged over the questions the judge scored, so the denominators can differ when a judge call fails (the `Judge failed` column). `Passage tokens (est.)` is estimated as characters / 3. The `vi_RAG` gold answers were aligned with LLMs per the dataset card (Mixtral 8x22B, GPT-4). The rag-mini-wikipedia data is `cc-by-3.0` per its dataset card.

The answer eval was run twice on 2026-11-12; the first run had a faithfulness-judge bug, since fixed, and the tables here are from the second run. Correctness moved by up to 0.07 between the two runs with no change to the correctness judge, so differences smaller than that are within run-to-run variance and should not be read as one method beating another.

## Lessons from production
- Measured on internal data, data not published. The same cross-encoder over a pool of 20 raised accuracy@1 from 30.9% to 63.8% and MRR@10 from 0.46 to 0.74, rescued 37% of queries and damaged 4.2%, at 213 ms p50 on CPU. On a second set, a hosted Cohere reranker scored 8.2 points above it.
- Measured on internal data, data not published. Hybrid plus rerank lifted recall@10 from 0.416 to 0.462, and p50 latency from 506 ms to 1,530 ms.
- Measured on internal data, data not published. LLM-based and small decision-model rerankers, pointwise and listwise, scored below no reranking at all.
- Measured on internal data, data not published. About 22% of the remaining misses traced back to label noise in the test set, which sets a ceiling no reranker can pass.
- Treat reranking as optional at runtime: skip it when the budget is nearly spent and fall back to retrieval order on any error, so a slow reranker never fails a request.
