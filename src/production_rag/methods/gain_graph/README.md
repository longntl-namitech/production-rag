<div align="center">

# Gain graph

**Two filtered seed chunks spread one step over a chunk graph whose edges favour related but new content. No LLM at index time.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/gain_graph.svg" alt="Each chunk is linked to its 10 nearest chunks whose cosine falls in a window, weighted by cos times sin and a hub penalty; at query time the dense top 10 are filtered by a cross-encoder or an LLM, the best 2 become seeds, one diffusion step over the graph picks the next chunks, and the rest of the filtered list fills up to k." width="100%"></p>

| | |
|---|---|
| **Stage** | Graph |
| **Extra** | `local-models` (the reranker); the graph itself needs only numpy |
| **LLM** | none at index time; `gain_graph` none at query time, `gain_graph_llm` one seed-filter call per query |
| **Eval variants** | retrieval eval `gain_graph`, `gain_graph_llm` (`core/eval/run_llm.py`) |
| **Compare with** | [`passage_graph`](../passage_graph/README.md): same zero-token chunk graph idea, unweighted 1-hop then rerank; [`hipporag`](../hipporag/README.md): LLM-built entity graph and PageRank |
| **Headline** | See [Results](#results) |

## When to use
- Multi-hop questions where the second piece of evidence is related to the first hit but says something the first hit does not (a bridge to a new entity), and an LLM graph index is too expensive.
- Corpora that change often: the graph is rebuilt from the stored vectors with no LLM call.

## When not to
- Single-hop lookups: the 2 seeds already hold the answer, and the diffused chunks only take slots from dense hits.
- No good seed filter: the paper's ablation shows that without the filter the method is no better than dense search (see [Paper numbers](#paper-numbers)).
- Very large corpora: nearest neighbours are computed in blocks of 1,024 chunks against all chunks, so index time grows with N².

## How it works
Dense search ranks chunks by similarity to the question, so a chunk that is needed for the second hop but does not resemble the question stays out of the top k. HippoRAG and LightRAG reach it through an entity graph that costs an LLM call per chunk. G³RAG reaches it through a graph built only from the chunk vectors, with edges that prefer neighbours that are related but not redundant.

### Graph (index time, 0 tokens)
- **Candidates:** each chunk's 10 nearest chunks by cosine `x` of the stored dense vectors (the same blocked numpy search as `passage_graph`).
- **Window:** an edge is kept only when `0.25 <= x <= 0.7`. Below the window the pair is noise, above it the neighbour is near-duplicate content.
- **Geometric gain:** the edge weight starts as `g(x) = x · sqrt(1 - x²)`, that is cos θ · sin θ. `cos θ` is relevance; `sin θ` is the part of the neighbour orthogonal to the source chunk, the new information it adds. The product peaks at `x = 0.707` and falls to 0 at 0 and at 1.
- **Hub penalty:** `w(i → j) = g(x) · exp(-β · ρ_j)` with `ρ_j = (1/N) Σ_k cos(j, k)`, the target's mean cosine to every chunk, and `β = 0.1`. Chunks that resemble the whole corpus (hubs) attract less weight. `ρ` is one matrix-vector product: `X · ΣX / N` on normalised vectors. The penalty depends on the target, so edges are directed.
- Saved as `[source, target, weight]` JSON under `.cache/graph/<key>/gain_graph.json`. The key includes K, the window and β, so changing any of them builds a new graph instead of reusing the old one.

### Seeds
- Dense top 10 (or top k when k is larger).
- `gain_graph`: the configured cross-encoder reorders them (no reranker: dense order). 0 tokens.
- `gain_graph_llm`: [`llm_rerank`](../llm_rerank/README.md)'s prompt scores them 0-10, as the paper's LLM filter does. An unusable reply keeps the dense order and flags `graph fallback`.
- The first 2 are the seeds.

### One diffusion step
- `p' = 1/2` on each seed, 0 elsewhere; `p = p' · T`, where `T` is the edge weights normalised per source chunk. One step only, no iteration.
- The paper compares this with Personalized PageRank, greedy walk and beam search on the same graph; one step was best (repeated propagation spreads mass to noisy nodes). `core/graph/ppr.py` is therefore not used here.
- Seeds are removed from `p`; the top `k - 2` chunks by `p` follow the seeds, scored by their diffusion value.

### Fill and fallback
- Slots left after seeds and diffused chunks are filled from the rest of the filtered list, in filter order.
- When diffusion reaches no chunk (no edge in the window around the seeds), the result is the filtered list cut to k, flagged `graph fallback`, so the eval can count it. It is never empty.

### Values and where they come from

| Value | Here | Source |
|---|---|---|
| Edge weight | `x · sqrt(1 - x²)` | paper §4.1, eq. 4 |
| Window | `[0.25, 0.7]` | paper uses `[0.1, 0.7]` for NV-Embed-v2 (§4.1); lower bound re-measured for jina-v5-nano (my call, below) |
| Hub penalty | `exp(-β · ρ_j)`, global mean cosine | paper §4.2, eq. 5-6 |
| β | 0.1 | paper §5.1: 0.1 for 2Wiki and HotpotQA, 0.7 for MuSiQue |
| Candidates per chunk K | 10 | my call: the paper's dense version compares all pairs; its scalability appendix C.6 keeps a fixed number of ANN candidates per chunk |
| Dense candidates / seeds | 10 / 2 | paper §5.1 (k = 10, s = 2) |
| Diffusion | one step | paper §4.3, eq. 8 |
| Seed filter | cross-encoder or LLM | paper uses an LLM; the cross-encoder variant is this repo's zero-token option |

**Window measurement (my call).** The paper's 0.1 sits near the noise floor of NV-Embed-v2. Cosines of `jinaai/jina-embeddings-v5-text-nano-retrieval` sit higher, so 0.1 would keep almost every candidate. Measured on the 2wiki eval corpus (880 recursive-800 chunks):

| | p5 | p50 | p90 | p99 |
|---|---|---|---|---|
| 20k random chunk pairs | -0.007 | 0.102 | 0.253 | 0.421 |
| Top-10 neighbours | 0.284 | 0.407 | 0.636 | 0.790 |

The lower bound is the random-pair p90 rounded to 0.05 (0.25), the noise floor for this model. The upper bound stays at 0.7 because 93% of top-10 candidates fall in `[0.25, 0.7]`. Only the 2wiki corpus was measured; Vietnamese (tvpl) cosines may sit elsewhere.

### Paper numbers
From the G³RAG paper: 1,000 questions per dataset from HippoRAG's versions of MuSiQue, 2WikiMultiHopQA and HotpotQA, 5 passages to the reader, NV-Embed-v2 embeddings and Llama-3.3-70B. Not reproduced here.

| | MuSiQue F1 | 2Wiki F1 | HotpotQA F1 | Avg F1 |
|---|---|---|---|---|
| Dense (NV-Embed-v2) | 46.21 | 60.41 | 75.25 | 60.62 |
| HippoRAG 2 | 47.60 | 70.57 | 75.30 | 64.49 |
| G³RAG | 52.28 | 69.20 | 78.00 | 66.49 |
| G³RAG without the LLM filter | 45.22 | 63.03 | 73.33 | 60.53 |
| G³RAG without the hub penalty | 50.65 | 68.49 | 77.60 | 65.58 |
| G³RAG with PPR instead of one step | 51.02 | 68.79 | 77.14 | 65.65 |

- Index cost on MuSiQue (Table 2): G³RAG 0 tokens, under 30 min; HippoRAG 2 14.47M tokens; LightRAG 86.80M; LinearRAG 1.24M (BERT NER).
- Significance (Table 6): G³RAG vs HippoRAG 2 is significant on MuSiQue (+4.68) and HotpotQA (+2.70), not on 2Wiki (-1.37, p = 0.26).
- Most of the gain over dense comes from the seed filter (Table 7): without it G³RAG is at dense level. This is why this repo ships the filter in two forms.

Code: [`graph.py`](graph.py), [`pipeline.py`](pipeline.py). The authors' code (github.com/deeplearning-LI/G3RAG) has no license; this is a reimplementation from the paper.

## Run

```bash
uv run --extra local-models python -m production_rag.methods.gain_graph.example
# with OPENAI_API_KEY set, the example also runs gain_graph_llm
```

## Results
Retrieval eval, 0 LLM tokens, 2026-11-30 (`results/gain_graph_2wiki.json`, `results/gain_graph_tvpl.json`). All four rows search the same recursive-800 chunks except `hybrid_weighted_rrf`, which uses its own collection. The runner asks every method for k = 100.

**2wiki** (100 multi-hop questions, 750 documents):

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms |
|---|---|---|---|---|---|
| `chunk_recursive_800` (dense) | 0.830 | 0.953 | 0.980 | 0.823 | 18 |
| `hybrid_weighted_rrf` | 0.823 | 0.960 | 0.978 | 0.821 | 22 |
| `passage_graph` | 0.780 | 0.965 | 0.975 | 0.787 | 302 |
| `gain_graph` | **0.873** | **0.985** | 0.975 | **0.833** | 323 |

**tvpl** (1,000 Vietnamese legal questions, 10,576 documents, mostly single-hop):

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms |
|---|---|---|---|---|---|
| `chunk_recursive_800` (dense) | 0.914 | 0.976 | 0.786 | 0.809 | 21 |
| `hybrid_weighted_rrf` | 0.919 | 0.978 | 0.784 | 0.808 | 22 |
| `passage_graph` | 0.919 | 0.967 | 0.797 | 0.818 | 382 |
| `gain_graph` | 0.879 | 0.976 | 0.779 | 0.793 | 563 |

Reading:
- On multi-hop 2wiki, `gain_graph` has the best recall@10 (+4.3 points over dense) and recall@100; on single-hop tvpl it loses 3.5 points of recall@10, as the paper's "when not to" predicts: diffused chunks take slots from good dense hits.
- Not isolated yet: the gain includes the cross-encoder, which reorders the dense top 100 before the 2 seeds are taken; dense has no reranker. A diffusion-off ablation (same filter, no graph) was started and stopped before it finished, so how much of the +4.3 comes from the graph is unknown.
- tvpl: 113 of 1,000 queries fell back (no edge in the window around the seeds). The window was measured on 2wiki only; Vietnamese cosines likely need their own lower bound.
- `gain_graph_llm` not run. Estimate: about 336k tokens on 2wiki and 3.4M on tvpl (upper bound).
- 100 questions on 2wiki is a small sample; differences of a few points are within noise.

## References
- Li, Xing, Tao, Guo, Xu. [Geometric Gain Graph: Zero-Token Graph Construction for Multi-Hop RAG](https://arxiv.org/abs/2609.19622) (G³RAG). NeurIPS 2026. The method reimplemented here.
- Gutiérrez et al. [From RAG to Memory: Non-Parametric Continual Learning for Large Language Models](https://arxiv.org/abs/2502.14802) (HippoRAG 2). ICML 2025. The main baseline in the paper; see [`hipporag`](../hipporag/README.md).
- [LinearRAG: Linear Graph Retrieval Augmented Generation on Large-scale Corpora](https://arxiv.org/abs/2510.10114). ICLR 2026. Relation-free graph, another low-cost baseline in the paper.
- Wang et al. [Knowledge Graph Prompting for Multi-Document Question Answering](https://doi.org/10.1609/aaai.v38i17.29889). AAAI 2024. Passage graph from similarity, the idea behind [`passage_graph`](../passage_graph/README.md).
- Radovanović, Nanopoulos, Ivanović. [Hubs in Space: Popular Nearest Neighbors in High-Dimensional Data](https://www.jmlr.org/papers/v11/radovanovic10a.html). JMLR 2010. Why some vectors are everyone's neighbour.
- Schnitzer, Flexer, Schedl, Widmer. [Local and Global Scaling Reduce Hubs in Space](https://www.jmlr.org/papers/v13/schnitzer12a.html). JMLR 2012. Mutual proximity, a hubness correction the paper relates its penalty to.
- Conneau et al. [Word Translation Without Parallel Data](https://arxiv.org/abs/1710.04087). ICLR 2018. CSLS, the same target-density correction idea.
- Page, Brin, Motwani, Winograd. The PageRank Citation Ranking: Bringing Order to the Web. Stanford tech report, 1999. The iterative alternative the one-step diffusion is compared with.
- When graph structure pays for itself: [BM25 Wins at Scale](https://arxiv.org/abs/2607.26497) (2026), [When Is Graph Structure Worth Its Cost?](https://arxiv.org/abs/2609.18099) (2026), [Do We Still Need GraphRAG?](https://arxiv.org/abs/2604.09666) (2026).
