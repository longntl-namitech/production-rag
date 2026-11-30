<div align="center">

# Dense retrieval

**One embedding call per request, cosine search in Qdrant.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/dense.svg" alt="The query is embedded once with the Jina model or an OpenAI-compatible endpoint, and Qdrant returns the top k chunks by cosine similarity." width="100%"></p>

| | |
|---|---|
| **Stage** | Retrieve |
| **Extra** | `local-models` |
| **LLM** | none |
| **Eval variants** | `dense` |
| **Headline** | nDCG@10 0.762 on SciFact and 0.818 on TVPL (the best method here on TVPL), about 21 ms p50 |

## When to use
- Queries are phrased differently from the documents (paraphrases, questions against statements).
- You need one method that is good across domains and languages.

## When not to
- Exact identifiers, codes, article numbers or rare names matter most. Dense models blur them; BM25 keeps them.
- You cannot afford an embedding call per query (it is the slowest leg here, ~20 ms on CPU per query with a 212M model).

## How it works
Dense retrieval maps queries and chunks into the same vector space, where texts with similar meaning sit close together even when they share no words. Search is then a nearest-neighbour lookup.

### Asymmetric embedding
- The model is `jina-embeddings-v5-text-nano-retrieval` (212M parameters), run locally on CPU.
- It is a retrieval model with two prompts: one for queries and one for documents. A short question and the passage that answers it look very different, and the two prompts let the model place them close together anyway. Embedding a query with the document prompt, or the reverse, would lose that.
- Weights are loaded in float32, because bfloat16 weights run slowly on most CPUs.

### Document vectors
- At index time each chunk is embedded together with its document title, so the vector knows what the chunk is about even when the chunk does not say it.
- Vectors have 768 dimensions and are normalised to unit length, and Qdrant compares them by cosine similarity.
- The stored text stays the raw chunk; only the vector sees the title.

### Query vector
- The query is embedded once per request, however many result sets that request asks for, and the dense vector is only computed when some search in the request needs it.
- This one embedding call is the main cost of the method.

### Nearest-neighbour search
- Qdrant returns the top k chunks by cosine similarity (k is 10 by default). There is no keyword signal, so exact identifiers and rare names are only matched as well as the model happens to encode them.
- The whole search runs under a 4-second deadline.

### Remote embedder
- Any OpenAI-compatible embeddings endpoint can replace the local model. It uses the same call for queries and documents, so the query/document asymmetry above depends on the remote model.

Code: [`embedders/jina_local.py`](../../core/embedders/jina_local.py), [`embedders/openai_compat.py`](../../core/embedders/openai_compat.py), [`pipeline/search.py`](../../core/pipeline/search.py).

## Run

```bash
uv run --extra local-models python -m production_rag.methods.dense.example
```

## Results
SciFact:

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms | Rescue | Damage |
|---|---|---|---|---|---|---|---|---|
| `dense` | 0.876 | 0.970 | 0.730 | 0.762 | 21 | 26 |  |  |

TVPL (Vietnamese legal):

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms | Rescue | Damage |
|---|---|---|---|---|---|---|---|---|
| `dense` | 0.921 | 0.985 | 0.797 | 0.818 | 22 | 30 |  |  |

On TVPL, dense alone is the best method in this repo (see [hybrid fusion](../hybrid_fusion/README.md)).

## Lessons from building this repo
- Warm every model before the first timed query (`warm_up`). Otherwise the first query spends its whole 4 s deadline loading weights.
