<div align="center">

# HippoRAG

**Facts that match the query seed Personalized PageRank over entities and passages.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/hipporag.svg" alt="The entity graph gets passage nodes and synonym edges; at query time the top facts are matched by embedding, an LLM filters them, their entities and the dense passages seed Personalized PageRank, and passages are ranked by their PageRank score." width="100%"></p>

| | |
|---|---|
| **Stage** | Graph |
| **Extra** | `graph`, `local-models` |
| **LLM** | at index time (graph extraction); `hipporag` also one filter call per query, `hipporag_nofilter` none |
| **Eval variants** | retrieval eval `hipporag`, `hipporag_nofilter` |
| **Compare with** | [`lightrag`](../lightrag/README.md): same graph, ranked by votes instead of PageRank |
| **Headline** | Not measured yet |

## When to use
- Multi-hop questions where the answer passage is two entities away from what the question names.

## When not to
- Single-hop questions on a small corpus: dense search already finds the passage.

## How it works
A multi-hop answer passage often shares nothing with the question except an entity in between. HippoRAG puts entities and passages in one graph and lets Personalized PageRank spread from what the question matches to what is a hop or two away.

### Graph
- A copy of index E (see [`lightrag`](../lightrag/README.md)), plus one passage node per chunk linked to the entities in it, plus synonym edges between entities whose name embeddings have cosine 0.8 or more.
- Saved as `hipporag.json`, written last. The facts (`head | relation | tail`) go to `<collection>__facts`.

### Facts and filter
- The top 5 facts by query embedding are the candidates.
- `hipporag` asks an LLM which of them help. An unusable reply keeps all 5 and flags `graph fallback`, but the PageRank result is still used. `hipporag_nofilter` skips the call.

### Personalized PageRank
- Seeds: each kept fact's two entities, weighted by the mean score of the kept facts that contain them, plus the passage nodes of the top 100 dense chunks at 0.05 times their score.
- PageRank with damping 0.5 ranks the passage nodes; their chunks are the result, scored by PageRank.
- No kept fact or no PageRank result: plain dense search, flagged `graph fallback`.

### Values to check
Chosen here, to check against the paper: synonym threshold 0.8, 5 fact candidates, passage weight 0.05, damping 0.5.

Source: Gutiérrez et al., [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models](https://arxiv.org/abs/2502.14802) (HippoRAG 2), ICML 2025. Original HippoRAG: [NeurIPS 2024](https://doi.org/10.52202/079017-1902). Own prompts, reimplemented from the papers.

Code: [`facts.py`](facts.py), [`pipeline.py`](pipeline.py), [`core/graph/ppr.py`](../../core/graph/ppr.py).

## Run

```bash
OPENAI_API_KEY=... uv run --extra graph --extra local-models python -m production_rag.methods.hipporag.example
```

## Results
Not run yet. The retrieval eval arm exists (`core/eval/run_llm.py`), but the runs were not done. Index cost was measured on 50 chunks of each dataset: [`results/graph_measure_*.json`](../../../../results/). Run any eval with `--estimate-only` first; the shared graph index alone is about 4M tokens on a 350-500 document sample.
