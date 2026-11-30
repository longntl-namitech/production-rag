<div align="center">

# Hybrid fusion

**Dense and BM25 legs fused inside Qdrant: RRF, DBSF, weighted RRF.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/hybrid_fusion.svg" alt="A dense leg and a sparse leg run as Qdrant prefetches, and the outer query fuses them with reciprocal rank fusion, distribution-based score fusion or weighted RRF in one round trip." width="100%"></p>

| | |
|---|---|
| **Stage** | Retrieve |
| **Extra** | `local-models` |
| **LLM** | none |
| **Eval variants** | `hybrid_rrf`, `hybrid_dbsf`, `hybrid_weighted_rrf` |
| **Headline** | `hybrid_weighted_rrf` is the best method on SciFact (nDCG@10 0.769); on TVPL dense alone is still slightly better (0.818 against 0.808) |

## When to use
- You do not know in advance whether queries will be keyword-like or paraphrased, and want one method that is never the worst.

## When not to
- One leg is clearly stronger on your data. On TVPL, dense alone beats every hybrid here: fusing in a weaker BM25 leg pulls good dense results down.

## How it works
Dense and BM25 fail on different queries: dense blurs exact identifiers, BM25 misses paraphrases. Hybrid search runs both and merges their rankings, so a chunk that either leg ranks well can reach the top.

### Two legs
- The dense leg is [dense retrieval](../dense/README.md); the sparse leg is [BM25](../bm25/README.md) with IDF and no stopword list.
- Both search the same chunks in the same collection, so a chunk found by both legs is recognised as one result.

### Candidate pools
- Each leg first retrieves its own candidates: 4 times the number of results asked for (40 for the default k of 10).
- The wider pool gives a chunk that only one leg ranks highly room to enter the fused list, without fusing the whole collection.

### Fusion
The two legs score on different scales: cosine similarity for dense, an unbounded BM25 sum for sparse. Adding raw scores would let one leg dominate, so each variant puts them on a common footing first.
- `hybrid_rrf`, reciprocal rank fusion: each leg contributes a score that shrinks with the chunk's rank in that leg, and the contributions are added. Only ranks are used, so the scales never matter, but how far ahead the top hit was is lost. Both legs count equally.
- `hybrid_dbsf`, distribution-based score fusion: each leg's scores are normalised using that leg's own score distribution, then added. It keeps how far apart the scores are, which RRF throws away.
- `hybrid_weighted_rrf`: RRF where the dense leg counts 1.0 and the sparse leg 0.5, so BM25 can still promote a chunk but cannot overrule a strong dense ranking on its own. This is the default variant.

### In-database fusion
- The two candidate searches and the fusion all run inside Qdrant as one query, so hybrid costs one round trip, not two searches plus a merge in the application. The extra cost over dense alone is the BM25 query encoding and the second candidate search.
- Weighted RRF needs Qdrant 1.17 or newer.

### Several subqueries
- When a method sends several rewrites of the query ([multi-query](../multi_query/README.md)), each is fused on its own, and the results are merged by keeping each chunk's best score.

Code: [`pipeline.py`](pipeline.py), [`fusion.py`](../../core/fusion.py).

## Run

```bash
uv run --extra local-models python -m production_rag.methods.hybrid_fusion.example
```

## Results
SciFact:

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms | Rescue | Damage |
|---|---|---|---|---|---|---|---|---|
| `dense` | 0.876 | 0.970 | 0.730 | 0.762 | 21 | 26 |  |  |
| `bm25` | 0.809 | 0.921 | 0.647 | 0.683 | 7 | 8 |  |  |
| `hybrid_rrf` | 0.882 | 0.973 | 0.718 | 0.755 | 23 | 28 |  |  |
| `hybrid_dbsf` | 0.880 | 0.957 | 0.716 | 0.752 | 23 | 27 |  |  |
| `hybrid_weighted_rrf` | 0.888 | 0.977 | 0.736 | 0.769 | 23 | 26 |  |  |

TVPL (Vietnamese legal):

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms | Rescue | Damage |
|---|---|---|---|---|---|---|---|---|
| `dense` | 0.921 | 0.985 | 0.797 | 0.818 | 22 | 30 |  |  |
| `bm25` | 0.800 | 0.915 | 0.641 | 0.669 | 7 | 9 |  |  |
| `hybrid_rrf` | 0.912 | 0.974 | 0.757 | 0.786 | 26 | 36 |  |  |
| `hybrid_dbsf` | 0.899 | 0.963 | 0.773 | 0.793 | 25 | 32 |  |  |
| `hybrid_weighted_rrf` | 0.919 | 0.978 | 0.784 | 0.808 | 26 | 31 |  |  |

- Weighted RRF is the best hybrid on both sets and the best method overall on SciFact.
- Plain RRF treats the two legs as equals; when the sparse leg is clearly weaker (TVPL) it costs 0.03 nDCG@10 against dense alone.
- The weights were set once (dense 1.0, sparse 0.5) and not tuned on these test sets.

### Answer quality

Run 2026-11-12, `gpt-5.4-nano`, top 5 passages. Full tables: [mini_wiki](../../../../results/answer_mini_wiki.md), [vi_legal](../../../../results/answer_vi_legal.md).

mini_wiki (150 questions, English):

| Method | Correctness | Faithfulness | Abstained | Retrieval p50 ms | Rewrite p50 ms | Generation p50 ms | RAG tokens / question | Passage tokens (est.) | Failed | Judge failed |
|---|---|---|---|---|---|---|---|---|---|---|
| `naive_rag` | 0.797 | 97.3% | 8.7% | 30 |  | 900 | 633 | 757 | 0 | 0 |
| `hybrid_fusion` | 0.813 | 96.7% | 8.7% | 31 |  | 837 | 655 | 793 | 0 | 0 |

vi_legal (100 questions, Vietnamese legal):

| Method | Correctness | Faithfulness | Abstained | Retrieval p50 ms | Rewrite p50 ms | Generation p50 ms | RAG tokens / question | Passage tokens (est.) | Failed | Judge failed |
|---|---|---|---|---|---|---|---|---|---|---|
| `naive_rag` | 0.620 | 98.0% | 18.0% | 34 |  | 1224 | 1200 | 1153 | 0 | 0 |
| `hybrid_fusion` | 0.580 | 95.0% | 23.0% | 38 |  | 1260 | 1213 | 1169 | 0 | 0 |

Answer quality is judged by the same model that writes the answers (`gpt-5.4-nano`), which can flatter its own answers. All methods share the generator and the judge. Abstentions count as incorrect and faithful, so a method that abstains more can score higher on faithfulness. Correctness and faithfulness are averaged over the questions the judge scored, so the denominators can differ when a judge call fails (the `Judge failed` column). `Passage tokens (est.)` is estimated as characters / 3. The `vi_RAG` gold answers were aligned with LLMs per the dataset card (Mixtral 8x22B, GPT-4). The rag-mini-wikipedia data is `cc-by-3.0` per its dataset card.

The answer eval was run twice on 2026-11-12; the first run had a faithfulness-judge bug, since fixed, and the tables here are from the second run. Correctness moved by up to 0.07 between the two runs with no change to the correctness judge, so differences smaller than that are within run-to-run variance and should not be read as one method beating another.

## Lessons from production
- Measured on internal data, data not published. The same audit found that scores from three sources sat on incompatible scales, and that chunks of one document collapsed into the worst-ranked one.
- Measured on internal data, data not published. Hybrid beat dense alone by a little: recall@10 0.416 vs 0.403, keyword alone 0.301.
