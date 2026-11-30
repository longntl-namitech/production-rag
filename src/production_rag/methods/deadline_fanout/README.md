<div align="center">

# Deadline budget and spec fan-out

**One time budget for the whole call, one task per spec.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/deadline_fanout.svg" alt="A request carries one deadline budget, the query is embedded once, each spec runs as its own task under the remaining budget, and a failed spec comes back marked while the others still return." width="100%"></p>

| | |
|---|---|
| **Stage** | Retrieve |
| **Extra** | `local-models` |
| **LLM** | none |
| **Eval variants** | latency bench only, no retrieval row |
| **Headline** | At a 150 ms deadline the rerank spec is skipped on every query and p50 is 22 ms, against 366 ms at 2000 ms |

## When to use
- One request needs several searches with different filters or `k` (for example FAQ entries and documents), and a caller with a hard latency budget.

## How it works
Many real requests need more than one search: FAQ entries and documents, two filters, a cheap list and a reranked one. Run one after another, their latencies add up and one failure can sink the whole request. This method runs them as independent branches, called specs, side by side under a single time budget, so a slow branch cannot push the request past its budget and a failing branch only loses its own results.

### One deadline for the whole request
The caller gives one budget for the whole call, 4,000 ms by default. It becomes a single clock that every stage reads from, instead of a separate timeout per stage. Each stage asks how much time is left and plans accordingly, so a slow early stage leaves less for the later ones instead of pushing the request past its budget.

### Shared query embedding
The query is embedded once, and only for the kinds of vectors some spec actually needs (dense, sparse, or both). All specs reuse that work, so adding a spec adds a search, not another model call. If the budget is spent before embedding is done, there is nothing useful to return, and the whole request fails as expired.

### One task per spec
Each spec has its own filter, `k`, search type, and rerank and context settings, and runs as its own concurrent task bounded by whatever is left of the budget. The specs overlap in time instead of queuing. In Results the fan-out is only slightly faster than running the specs one by one (366 against 377 ms p50), because the reranked spec takes most of the time either way: with rerank skipped, p50 falls to 22 ms.

### Failure isolation
A spec that raises an error or runs out of time comes back marked failed, with only the kind of error and never its message, so internal details do not leak to the caller. The other specs still return their results. The caller gets a partial answer it can use instead of an error for the whole request.

### Optional stages give way first
Within a spec, the costly optional steps watch the same clock. Reranking is skipped when less than 300 ms is left and falls back to retrieval order on error ([`rerank`](../rerank/README.md)); context expansion returns the hits unexpanded if time runs out ([`context_expansion`](../context_expansion/README.md)). As the budget shrinks, a request degrades to cheaper results before it fails, which is what the 150 ms row in Results shows: the rerank spec is skipped and every spec still returns.

Code: [`pipeline/deadline.py`](../../core/pipeline/deadline.py), [`pipeline/search.py`](../../core/pipeline/search.py).

## Run

```bash
uv run --extra local-models python -m production_rag.methods.deadline_fanout.example
```

## Results
[`results/deadline_fanout_tvpl.md`](../../../../results/deadline_fanout_tvpl.md): 200 TVPL queries, base `hybrid_rrf`, three specs per request (`dense`, `sparse`, `hybrid_rerank`), CPU: arm, 10 cores, one query at a time. Each query runs at 2000, 500 and 150 ms in that order, then sequentially last, which favours sequential through warm caches. Requests that expire count in p50 and p95 at about the deadline. Read it as latency at a given completeness: the rerank columns show whether the reranked spec ran.

| Deadline ms | p50 ms | p95 ms | All specs ok | Partial | Expired | Rerank ok | Rerank skipped |
|---|---|---|---|---|---|---|---|
| 2000 | 366 | 382 | 100.0% | 0.0% | 0.0% | 100.0% | 0.0% |
| 500 | 364 | 377 | 100.0% | 0.0% | 0.0% | 100.0% | 0.0% |
| 150 | 22 | 26 | 100.0% | 0.0% | 0.0% | 0.0% | 100.0% |
| sequential | 377 | 390 | 100.0% | 0.0% | 0.0% | 100.0% | 0.0% |

## Lessons from building this repo
- Warm every model before the first timed query (`warm_up`). The first real request spent its whole budget loading the dense model and reranker and failed.
