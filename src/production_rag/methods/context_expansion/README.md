<div align="center">

# Context expansion

**Neighbour chunks or the whole document, added after ranking.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/context_expansion.svg" alt="After the search ranks the hits, neighbour chunks or the full document are fetched around each hit with one filtered scroll, so the scores never change." width="100%"></p>

| | |
|---|---|
| **Stage** | Context |
| **Extra** | `local-models` |
| **LLM** | none in the search itself; the answer eval uses one to answer |
| **Eval variants** | answer eval only, no retrieval row |
| **Headline** | vi_legal correctness 0.685 against 0.580 for `hybrid_fusion`, with about twice the passage tokens |

## When to use
- Chunks are small and the answer spans the chunk boundary, or a short FAQ entry should come back whole.

## How it works
Small chunks rank well, because a short chunk is about one thing, but they often hold only part of the answer. Context expansion separates the two jobs: search ranks small chunks, and only afterwards is each hit widened into the text around it before it goes to the generator.

### Search and rank as usual
The search itself is a normal hybrid search, by default `hybrid_weighted_rrf`, returning the top `k` chunks. Nothing about ranking changes: expansion runs after the final order is fixed, so neighbour text never affects scores, and the hits are exactly the ones the base search would return.

### Chunk position at index time
Every chunk is stored with the id of its document and its position in that document. This is what makes expansion possible later without re-reading the source: the neighbours of a hit are simply the chunks of the same document with nearby positions.

### Expand each hit
Two modes are available:
- **Neighbours**: add up to `n` chunks before and `m` after each hit (each at most 5). The default and the answer eval use one on each side. This suits long documents where the answer runs across a chunk boundary.
- **Full document**: replace the hit with every chunk of its document. This suits short documents, such as an FAQ entry, that should come back whole.

The chunks are fetched with one filtered lookup per hit, all hits at once, and joined in document order. The hit keeps its rank and score; only its text grows. Hits next to each other in the same document are not merged, so their expanded text can overlap, and two hits from one document in full mode carry the same text twice.

### The trade-off
Expansion buys context with prompt tokens. With one neighbour on each side, the passage tokens sent to the generator roughly doubled on vi_legal, where documents are split into many chunks, and grew far less on mini_wiki, where most documents are a single chunk (see Results).

### Budget guard
Like reranking, expansion is optional at runtime. It gets whatever is left of the request budget, minus a small safety margin, and if it runs out the hits are returned unexpanded instead of failing the search.

Code: [`pipeline/context.py`](../../core/pipeline/context.py).

## Run

```bash
uv run --extra local-models python -m production_rag.methods.context_expansion.example
```

## Results
Expansion runs after ranking, so the retrieval ranking cannot change and there is no retrieval row. The answer eval measures it through the passages sent to the generator. The answer eval indexes 800-character chunks: mini_wiki has 3200 documents in 3613 chunks and vi_legal has 2125 documents in 5788 chunks, so vi_legal documents split far more often. Behaviour is also covered by tests (`test_expand_prev_next`, `test_expand_full_document`, `test_context_expansion_applied`).

Run 2026-11-12, `gpt-5.4-nano`, top 5 passages. Full tables: [mini_wiki](../../../../results/answer_mini_wiki.md), [vi_legal](../../../../results/answer_vi_legal.md).

mini_wiki (150 questions, English):

| Method | Correctness | Faithfulness | Abstained | Retrieval p50 ms | Rewrite p50 ms | Generation p50 ms | RAG tokens / question | Passage tokens (est.) | Failed | Judge failed |
|---|---|---|---|---|---|---|---|---|---|---|
| `hybrid_fusion` | 0.813 | 96.7% | 8.7% | 31 |  | 837 | 655 | 793 | 0 | 0 |
| `context_expansion` | 0.830 | 96.0% | 8.7% | 35 |  | 804 | 744 | 932 | 0 | 0 |

vi_legal (100 questions, Vietnamese legal):

| Method | Correctness | Faithfulness | Abstained | Retrieval p50 ms | Rewrite p50 ms | Generation p50 ms | RAG tokens / question | Passage tokens (est.) | Failed | Judge failed |
|---|---|---|---|---|---|---|---|---|---|---|
| `hybrid_fusion` | 0.580 | 95.0% | 23.0% | 38 |  | 1260 | 1213 | 1169 | 0 | 0 |
| `context_expansion` | 0.685 | 92.0% | 15.0% | 37 |  | 1209 | 2455 | 2570 | 0 | 0 |

Answer quality is judged by the same model that writes the answers (`gpt-5.4-nano`), which can flatter its own answers. All methods share the generator and the judge. Abstentions count as incorrect and faithful, so a method that abstains more can score higher on faithfulness. Correctness and faithfulness are averaged over the questions the judge scored, so the denominators can differ when a judge call fails (the `Judge failed` column). `Passage tokens (est.)` is estimated as characters / 3. The `vi_RAG` gold answers were aligned with LLMs per the dataset card (Mixtral 8x22B, GPT-4). The rag-mini-wikipedia data is `cc-by-3.0` per its dataset card.

The answer eval was run twice on 2026-11-12; the first run had a faithfulness-judge bug, since fixed, and the tables here are from the second run. Correctness moved by up to 0.07 between the two runs with no change to the correctness judge, so differences smaller than that are within run-to-run variance and should not be read as one method beating another.
