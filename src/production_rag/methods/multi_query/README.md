<div align="center">

# Multi-query merge

**Each subquery retrieves on its own, and each chunk keeps its best score.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/multi_query.svg" alt="A list of up to 8 subqueries is embedded in one call, each is searched with the same spec, the results are merged so each chunk appears once with its best score, and an optional rerank scores against the original question." width="100%"></p>

| | |
|---|---|
| **Stage** | Query rewrite |
| **Extra** | `local-models` |
| **LLM** | none in the search itself; the answer eval uses one for the rewrite |
| **Eval variants** | `multi_query` |
| **Headline** | nDCG@10 0.775 on SciFact and 0.809 on TVPL, against 0.770 and 0.808 for `hybrid_weighted_rrf` |

## When to use
- A question has several parts, or a rewriter produces several phrasings, and each should retrieve on its own.

## How it works
One phrasing of a question finds the passages whose wording or meaning sits close to it, and misses the ones phrased differently. Multi-query searches several phrasings of the same need, each on its own, and pools what they find.

### Rephrasings
- An LLM writes 3 rephrasings of the question in the same language: synonyms, a shorter keyword form, a more specific form, without answering it. The output is capped at 256 tokens.
- Rephrasings that repeat the question or each other (ignoring case) are dropped. The original question is always searched first, so the rephrasings can only add results, not replace the question's own.
- If the LLM output is unusable (not valid, cut at the cap, or the call fails), there are no rephrasings and the question is searched alone.
- The search step itself takes any list of up to 8 queries, so the same merge also serves step-back and query decomposition.

### One embedding pass
All queries are embedded together, once per vector kind (dense and sparse), rather than one call per query. The extra queries cost search calls but not extra round trips to the embedder.

### Retrieve per query
Each query runs the full base search (by default `hybrid_weighted_rrf`) on its own, with the same settings and the same top k. A rephrasing is not mixed into the others' vectors, so a phrasing that is good at finding one passage keeps that strength.

### Merge by best score
- The result lists are combined so each chunk appears once, with the highest score any query gave it, then the top k are kept.
- This rewards a chunk that one phrasing finds strongly. It does not reward a chunk for being found by many phrasings, as a fusion by rank would; a chunk that every phrasing finds only weakly stays low.

### Rerank against the original question
- With a base that reranks, the merged pool (wider than k: 4 times k, up to 100) is rescored against one query: the original question if given, else the first query in the list. The reranker then judges against the whole need, not one rephrasing or fragment.
- Asking for a separate rerank question with a base that does not rerank is rejected rather than silently ignored.

Code: [`rewrite.py`](rewrite.py), [`pipeline.py`](pipeline.py), [`core/pipeline/search.py`](../../core/pipeline/search.py), [`core/pipeline/merge.py`](../../core/pipeline/merge.py).

## Run

```bash
uv run --extra local-models python -m production_rag.methods.multi_query.example
```

## Results
Retrieval, from the LLM retrieval eval run 2026-11-13 (`core/eval/run_llm.py`), nDCG@10: 0.775 on SciFact and 0.809 on TVPL, against 0.770 and 0.808 for `hybrid_weighted_rrf` in the same run, about 1.4 s p50 for the rewrite. Full tables: [SciFact](../../../../results/query_side_scifact.md), [TVPL](../../../../results/query_side_tvpl.md).

Answer eval: `Rewrite p50 ms` is the rewrite call; `RAG tokens / question` includes the rewrite and generation calls. Behaviour is also covered by tests (`test_multi_query_merged`).

Run 2026-11-12, `gpt-5.4-nano`, top 5 passages. Full tables: [mini_wiki](../../../../results/answer_mini_wiki.md), [vi_legal](../../../../results/answer_vi_legal.md).

mini_wiki (150 questions, English):

| Method | Correctness | Faithfulness | Abstained | Retrieval p50 ms | Rewrite p50 ms | Generation p50 ms | RAG tokens / question | Passage tokens (est.) | Failed | Judge failed |
|---|---|---|---|---|---|---|---|---|---|---|
| `hybrid_fusion` | 0.813 | 96.7% | 8.7% | 31 |  | 837 | 655 | 793 | 0 | 0 |
| `multi_query` | 0.817 | 96.0% | 8.0% | 41 | 1128 | 804 | 834 | 801 | 0 | 0 |

vi_legal (100 questions, Vietnamese legal):

| Method | Correctness | Faithfulness | Abstained | Retrieval p50 ms | Rewrite p50 ms | Generation p50 ms | RAG tokens / question | Passage tokens (est.) | Failed | Judge failed |
|---|---|---|---|---|---|---|---|---|---|---|
| `hybrid_fusion` | 0.580 | 95.0% | 23.0% | 38 |  | 1260 | 1213 | 1169 | 0 | 0 |
| `multi_query` | 0.610 | 97.0% | 18.0% | 66 | 1372 | 1190 | 1436 | 1171 | 0 | 0 |

Answer quality is judged by the same model that writes the answers (`gpt-5.4-nano`), which can flatter its own answers. All methods share the generator and the judge. Abstentions count as incorrect and faithful, so a method that abstains more can score higher on faithfulness. Correctness and faithfulness are averaged over the questions the judge scored, so the denominators can differ when a judge call fails (the `Judge failed` column). `Passage tokens (est.)` is estimated as characters / 3. The `vi_RAG` gold answers were aligned with LLMs per the dataset card (Mixtral 8x22B, GPT-4). The rag-mini-wikipedia data is `cc-by-3.0` per its dataset card.

The answer eval was run twice on 2026-11-12; the first run had a faithfulness-judge bug, since fixed, and the tables here are from the second run. Correctness moved by up to 0.07 between the two runs with no change to the correctness judge, so differences smaller than that are within run-to-run variance and should not be read as one method beating another.

## Lessons from production
- Measured on internal data, data not published. Overlapping retrieval with the query rewrite (speculative search) saved about 1 s per turn. That method needs an LLM and is on the roadmap.
