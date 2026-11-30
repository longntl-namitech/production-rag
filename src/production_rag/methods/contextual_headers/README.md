<div align="center">

# Contextual headers

**A context sentence for every chunk, written by an LLM at index time.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/contextual_headers.svg" alt="At index time an LLM reads each document and chunk and writes one sentence that places the chunk in the document; the sentence is embedded and BM25-encoded with the title and the chunk." width="100%"></p>

| | |
|---|---|
| **Stage** | Ingest |
| **Extra** | `local-models` |
| **LLM** | at index time (`OPENAI_API_KEY`) |
| **Eval variants** | `contextual_headers`, against `chunk_recursive_800` |
| **Headline** | No clear difference on a 100-query sample: nDCG@10 0.919 / 0.969 against 0.928 / 0.967 (SciFact / TVPL) |

The title prefix and the heading path already exist in the repo: `core/indexing.py` embeds every chunk as `title + "\n" + text`, and the `markdown` chunker prefixes each chunk with its heading path ([`chunking.py`](../../core/chunking.py)). This method adds only the part that is new: one LLM-written sentence per chunk. The baseline in the table is those existing title-only chunks.

## When to use
- Chunks lose their subject once they are cut out of the document: "Staff get twelve days." says nothing about leave without the page around it.

## When not to
- Documents are short or every chunk already names its subject. The sentence costs one LLM call per chunk at index time and adds nothing.

## How it works
A chunk cut out of its document often loses its subject: the document says what "it" or "staff" refers to, the chunk does not. The fix is to write that missing context down once, at index time, and let the retriever see it next to the chunk. Query time is unchanged.

### Chunking
- Documents are cut into recursive chunks of up to 800 characters (paragraphs first, then lines, sentences and words), the same as the `chunk_recursive_800` baseline, so the context sentence is the only difference.

### Context sentence
- For each chunk, an LLM reads the whole document and the chunk and writes one short sentence that says where the chunk sits in the document and what it is about, using names and terms from the document.
- The sentence is written in the document's language, with no preamble or quotes, and is capped at 200 tokens. A reply cut off by the cap is thrown away, not kept half-finished.
- A document longer than 12,000 characters is cut there before it goes into the prompt, which bounds the cost per call; a chunk from beyond that point is placed using only the start of the document.
- The cost is one LLM call per chunk, run 8 at a time. Each call carries the document, so long documents with many chunks pay for that document many times.

### What gets embedded
- The title, the context sentence and the chunk are embedded together, for both the dense vector and the BM25 vector, so the context helps both kinds of search.
- The stored and returned text stays the raw chunk. Reranking, display and generation see exactly what they would without this method.

### Caching
- Each sentence is cached on disk, keyed by the model, the prompt and the input, so a rerun costs no tokens. Changing the model or the prompt makes new keys.
- A failed, empty or cut-off generation is not cached, so it is retried next time. If the token budget runs out, the run stops, and what was already generated stays cached.

### All-or-nothing indexing
- If any chunk ends up with no context sentence, nothing is written to the collection. A collection with every chunk is reused as is on later runs, so a half-contextual one could never be repaired; failing the whole run instead means fixing the cause and rerunning, with the cache supplying what was already generated.
- Because a complete collection is reused, delete it after changing the chunking or the prompt.

### Search
- Search is plain dense retrieval over the contextual collection, with the same configuration as `chunk_recursive_800`.

Source: Anthropic, [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) (2024). Own prompt, reimplemented from the description.

Code: [`context.py`](context.py), [`pipeline.py`](pipeline.py).

## Run

```bash
OPENAI_API_KEY=... uv run --extra local-models python -m production_rag.methods.contextual_headers.example
```

Without a key the example says so and stops.

## Results
Run 2026-11-16, `gpt-5.4-nano`, on a sample: 100 queries, all their gold documents, and random other documents up to 350 on SciFact and 500 on TVPL. A full run is about 11.9M tokens on SciFact alone, over this project's 5M budget. Both rows use recursive 800-character chunks and dense search; only the context sentence differs. Full tables: [SciFact](../../../../results/contextual_headers_scifact.md), [TVPL](../../../../results/contextual_headers_tvpl.md).

| Method | SciFact ndcg@10 | SciFact recall@10 | TVPL ndcg@10 | TVPL recall@10 |
|---|---|---|---|---|
| `chunk_recursive_800` | 0.928 | 0.960 | 0.967 | 0.990 |
| `contextual_headers` | 0.919 | 0.960 | 0.969 | 0.993 |

No clear difference. A small corpus makes retrieval easy (recall@10 is 0.96 or more on every row), so this sample cannot show a gain. Indexing costs one LLM call per chunk: 860 chunks on SciFact, 874 on TVPL. The first run cut about 1 in 5 Vietnamese sentences at a 100-token cap, so the cap is now 200.
