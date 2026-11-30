<div align="center">

# BM25

**Sparse retrieval with IDF, and Vietnamese stopwords as an option.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/bm25.svg" alt="The query is optionally stripped of Vietnamese stopwords, encoded to term-frequency weights by fastembed, and searched in a sparse vector with IDF or in a copy with no modifier." width="100%"></p>

| | |
|---|---|
| **Stage** | Retrieve |
| **Extra** | none for search; the eval and example index dense vectors too, so they need `local-models` |
| **LLM** | none |
| **Eval variants** | `bm25_no_idf`, `bm25`, `bm25_vi_stopwords` |
| **Headline** | nDCG@10 0.683 on SciFact and 0.669 on TVPL; IDF is worth 0.08 and 0.03, and Vietnamese stopwords made TVPL worse |

Three variants share one index: `bm25_no_idf`, `bm25` (IDF on) and `bm25_vi_stopwords` (Vietnamese stopwords removed before encoding).

## When to use
- Exact terms carry the meaning: codes, article numbers, product names, rare words.
- As the second leg of a hybrid search, to catch what the dense model blurs.

## When not to
- Alone, on paraphrased questions: it trails dense retrieval by 0.08 to 0.15 nDCG@10 on both datasets here.

## How it works
BM25 scores a chunk by the query words it contains. A word counts more when it appears often in the chunk (with diminishing returns, and relative to the chunk's length) and when it is rare in the corpus (IDF). It matches exact words, so it never confuses two article numbers, but it cannot see that two different words mean the same thing.

### Term weights
- Each chunk, with its document title in front, is turned into a sparse vector: one entry per word, holding its BM25 term-frequency weight. The weights come from fastembed's `Qdrant/bm25` model.
- Text is Unicode-normalised first, because decomposed Vietnamese accents (common from macOS input) would otherwise split one syllable into several tokens.
- The default encoder is set up for English and stems words. The same encoder is used on the Vietnamese corpus.
- The query goes through the same encoder, and Qdrant scores each chunk by the query words it shares with it.

### IDF at query time
- The stored weights do not include IDF. Qdrant computes it from the collection's statistics when the query runs, so it stays correct as chunks are added, with no reindexing.
- Without IDF, a common word like "the" or "người" counts as much as a rare one, so a match on a frequent word can outrank a match on the one word that identifies the answer.

### No-IDF copy
- The same weights are stored a second time in a sparse vector with IDF switched off. It is not meant to be used, only to measure what IDF is worth on the same index (`bm25_no_idf`).

### Vietnamese stopword removal
- The `bm25_vi_stopwords` variant removes the words of the [stopwords/vietnamese-stopwords](https://github.com/stopwords/vietnamese-stopwords) list from both chunks and queries before encoding, and turns stemming off.
- Many Vietnamese stopwords span several syllables ("bởi vì") while the BM25 tokenizer sees one syllable at a time, so the list is matched as phrases on whole-syllable boundaries, longest phrase first.
- It keeps its own sparse vector with IDF on. The idea is to drop function words by hand; the results below show that IDF already does this, and that the list also drops words that matter.

Code: [`sparse/bm25.py`](../../core/sparse/bm25.py), [`store.py`](../../core/store.py).

## Run

```bash
uv run --extra local-models python -m production_rag.methods.bm25.example
```

## Results
SciFact:

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms | Rescue | Damage |
|---|---|---|---|---|---|---|---|---|
| `bm25_no_idf` | 0.714 | 0.859 | 0.572 | 0.601 | 6 | 8 |  |  |
| `bm25` | 0.809 | 0.921 | 0.647 | 0.683 | 7 | 8 |  |  |
| `bm25_vi_stopwords` | 0.793 | 0.886 | 0.627 | 0.661 | 7 | 8 |  |  |

TVPL (Vietnamese legal):

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms | Rescue | Damage |
|---|---|---|---|---|---|---|---|---|
| `bm25_no_idf` | 0.751 | 0.873 | 0.613 | 0.636 | 8 | 9 |  |  |
| `bm25` | 0.800 | 0.915 | 0.641 | 0.669 | 7 | 9 |  |  |
| `bm25_vi_stopwords` | 0.768 | 0.910 | 0.617 | 0.645 | 7 | 11 |  |  |

- IDF is worth 0.08 nDCG@10 on SciFact and 0.03 on TVPL.
- Removing Vietnamese stopwords made BM25 worse on TVPL (0.669 to 0.645 nDCG@10). The general-purpose list removes words that carry meaning in legal questions. For example "Người lao động được gia hạn trả nợ vay vốn để đi làm việc ở nước ngoài trong trường hợp nào?" becomes "lao động gia hạn nợ vay vốn đi trường hợp": "người", "trả", "làm việc" and "nước ngoài" are gone. IDF already down-weights words that are frequent in the corpus, which is what a stopword list tries to do by hand.

## Lessons from production
- Measured on internal data, data not published. An audit of a production hybrid index found the BM25 leg had no IDF, so Vietnamese stopwords drove its ranking.
