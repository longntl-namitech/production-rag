<div align="center">

# PathRAG

**Flow-pruned paths between the matched entities become the context.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/pathrag.svg" alt="An LLM gives keywords, which match entities; paths between pairs of matched entities are kept while their flow stays above a threshold; the paths become text, best path last, and their chunks are ranked by path score." width="100%"></p>

| | |
|---|---|
| **Stage** | Graph |
| **Extra** | `graph`, `local-models` |
| **LLM** | at index time (graph extraction) and one keyword call per query (`OPENAI_API_KEY`) |
| **Eval variants** | retrieval and answer eval `pathrag` |
| **Compare with** | [`lightrag`](../lightrag/README.md): same keywords and graph, but the context is a few paths instead of every matched entity and relation |
| **Headline** | Not measured yet |

## When to use
- Questions whose answer is a chain of relations between named things.

## When not to
- Only one entity matches: there is no pair to connect, and the method falls back to dense search.

## How it works
Handing the generator every matched entity and relation floods it with loosely related facts. PathRAG keeps only the paths that connect the matched entities, prunes weak branches by a flow rule, and gives the generator those few paths as text.

### Matching
Index E, entity vectors and the keyword call are the same as in [`lightrag`](../lightrag/README.md). The keywords match the top 10 entities.

### Flow pruning
- From each matched entity, resource 1.0 flows out. A node passes resource x 0.8 / degree to each neighbour, and a branch whose share is under 0.05 is cut, so paths through hubs die quickly.
- A path ends at the first other matched entity it reaches, after at most 3 hops. Its score is the mean resource over its nodes.
- A path and its reverse count once; the top 10 are kept.

### Context and chunks
- The context is one text block per path (`A --[relation]--> B`, then each node's description), lowest score first so the best path sits last, nearest the question, as the paper places them.
- The chunks come from the kept paths' nodes and edges in path order.
- Fewer than 2 matched entities, no path, or unusable keywords: plain dense search, flagged `graph fallback`.

### Values to check
Chosen here, to check against the paper: decay 0.8, threshold 0.05, 3 hops, 10 paths, 10 entities.

Source: Chen et al., [PathRAG: Pruning Graph-based Retrieval Augmented Generation with Relational Paths](https://doi.org/10.1609/aaai.v40i36.40268), AAAI 2026 (cited by DOI). Own prompts, reimplemented from the paper.

Code: [`paths.py`](paths.py), [`pipeline.py`](pipeline.py).

## Run

```bash
OPENAI_API_KEY=... uv run --extra graph --extra local-models python -m production_rag.methods.pathrag.example
```

## Results
Not run yet. The eval arms exist (retrieval: `core/eval/run_llm.py`, answer: `core/eval/answer.py`, global questions: `core/eval/global_eval.py`), but the paid runs were not done. Index cost was measured on 50 chunks of each dataset: [`results/graph_measure_*.json`](../../../../results/). Run any eval with `--estimate-only` first; the shared graph index alone is about 4M tokens on a 350-500 document sample.
