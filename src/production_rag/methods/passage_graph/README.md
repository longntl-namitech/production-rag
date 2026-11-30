<div align="center">

# Passage graph

**Dense seeds, their neighbours in a chunk graph, reranked together. No LLM.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/passage_graph.svg" alt="Chunks are linked to their 5 nearest neighbours, to the next chunk of the same document and to the chunks of the legal articles they cite; at query time dense search gives seed chunks, their 1-hop neighbours are added and the union is reranked." width="100%"></p>

| | |
|---|---|
| **Stage** | Graph |
| **Extra** | `local-models` (the reranker); the method itself needs only numpy |
| **LLM** | none |
| **Eval variants** | retrieval eval `passage_graph` (`core/eval/run_llm.py`), next to `chunk_recursive_800` |
| **Compare with** | [`context_expansion`](../context_expansion/README.md): that one adds neighbour chunks by position after ranking; this one adds graph neighbours before reranking, so they compete for the top k |
| **Headline** | Not measured yet |

## When to use
- The answer is spread over chunks that are similar or adjacent to the best hit, and a reranker is available.
- Vietnamese legal text where one article cites another ("theo quy định tại Điều 7").

## When not to
- No reranker: the seeds are the dense top k, so without a reranker the result is the dense top k.
- Very large corpora: the nearest-neighbour edges are computed in blocks of 1,024 chunks against all chunks at index time.

## How it works
- [`graph.py`](graph.py): edges of three kinds, stored as a JSON list. `knn`: each chunk to its 5 nearest chunks by cosine of the stored dense vectors. `next`: neighbouring chunks of the same document. `cites`: a chunk that mentions "Điều <n>" to the chunk whose heading is that article, in the same document only (a chunk's own heading is not a citation). The citation edge is not in the paper; it is this repo's addition for Vietnamese law.
- [`pipeline.py`](pipeline.py): `index` chunks the documents (recursive, 800 characters), indexes them and writes `.cache/graph/<key>/passage_graph.json`. `search` takes the dense top `min(k, 20)` as seeds, adds their 1-hop neighbours, scores the union by dense similarity, reranks it with the configured reranker and cuts to k.
- No neighbour added: plain dense search, flagged `graph fallback`.

Source: Wang et al., [Knowledge Graph Prompting for Multi-Document Question Answering](https://doi.org/10.1609/aaai.v38i17.29889), AAAI 2024. Only the graph construction is used, not the LLM traversal agent. Reimplemented from the paper.

## Run

```bash
uv run --extra graph --extra local-models python -m production_rag.methods.passage_graph.example
```

## Results
Not run yet. The retrieval eval arm exists (`core/eval/run_llm.py`), but the runs were not done. It calls no LLM, so its retrieval rows cost no tokens.
