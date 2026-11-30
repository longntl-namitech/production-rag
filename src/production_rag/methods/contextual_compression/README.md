<div align="center">

# Contextual compression

**Send only the sentences that help answer the question.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/contextual_compression.svg" alt="After retrieval an LLM reads the passages as numbered sentences and replies with the ids to keep, and the kept original sentences are sent on in their original order." width="100%"></p>

| | |
|---|---|
| **Stage** | Context |
| **Extra** | `local-models` |
| **LLM** | at query time (`OPENAI_API_KEY`) |
| **Eval variants** | answer eval only (`contextual_compression` front end) |
| **Compare with** | [`context_expansion`](../context_expansion/README.md): that one adds text around a hit, this one removes text from it. The context-compaction use case of the decision-models post by Aurimas Griciunas (score each piece of context and drop the stale ones instead of summarising) is close to this: sentences are kept by id and never rewritten |
| **Headline** | 88% fewer passage tokens on mini_wiki and 72% on vi_legal, with correctness within noise of `naive_rag` (0.800 / 0.562 against 0.810 / 0.575) |

## When to use
- Retrieved passages are long and mostly off-topic, so the prompt pays for tokens that do not help the answer.

## When not to
- Passages are already short (one or two sentences), or the answer needs the surrounding text: the extra LLM call costs more than it saves, and a trimmed passage can lose context the answer needs.

## How it works
A retrieved chunk is chosen because some part of it matches the question, but the rest of the chunk comes along too. Contextual compression adds a step between retrieval and generation that removes the parts that do not help, so the generator reads less text and less noise. It is extractive: text is only ever removed, never rewritten.

### Retrieval
Retrieval is [`naive_rag`](../naive_rag/README.md) unchanged: fixed 800-character chunks, dense search, top 5. Compression only works on what retrieval returns, so it cannot fix a miss; it only changes how much of each hit the generator sees.

### Sentence numbering
Every retrieved passage is split into sentences, at `.`, `!` or `?` and at every line break, and each sentence gets an id made of its passage number and its position, such as `[1.1]`, `[1.2]`, `[2.1]`. Numbering turns the task from "rewrite this passage" into "pick from this list", which is easier to check and cannot introduce new words.

### One selection call
One LLM call gets the question and all numbered passages, and is asked to reply with the ids of the sentences that help answer the question, keeping everything the answer needs and dropping the rest. The reply is a short list of ids, capped at 256 tokens, so the output side is cheap even when the input is long. The model judges relevance with the question in view, which is what makes the compression contextual: the same passage is cut differently for different questions.

### Rebuild from the original text
The kept ids are mapped back to the original sentences, which are joined in their original order within each passage. A passage with no kept sentence is dropped, so fewer than `k` passages can reach the generator. Because the output is always the source text, compression cannot add a claim the passages do not make. The trade-off is that a kept sentence loses its neighbours, so a sentence that only makes sense with the one before it can arrive without that context.

### Fallback
When the reply cannot be used (not valid JSON, cut off at the token cap, a failed call, an empty list, or no id that points to a real sentence), the passages are passed on whole, as `naive_rag` would. Ids that do not exist are ignored as long as at least one valid id remains. Running out of the token budget stops the request instead of falling back. The search deadline covers retrieval only, not the compression call.

### Why there is no retrieval row
Retrieval does not change, so nDCG@10 would be the same as the method it sits on. It is measured only in the answer eval, as the `contextual_compression` front end.

Sources: Xu et al., [RECOMP: Improving Retrieval-Augmented LMs with Compression and Selective Augmentation](https://arxiv.org/abs/2310.04408) (2023), and the contextual compressor pattern of LangChain. Own prompt, reimplemented from the descriptions.

Code: [`compress.py`](compress.py), [`pipeline.py`](pipeline.py).

## Run

```bash
OPENAI_API_KEY=... uv run --extra local-models python -m production_rag.methods.contextual_compression.example
```

Without a key the example prints the passages before compression and says so.

## Results
Run 2026-11-16, `gpt-5.4-nano` answers and judges, top 5 passages, on a sample to fit this project's 5M token budget: 50 mini_wiki questions and 40 vi_legal questions (237,236 and 417,636 tokens). Correctness moved by up to 0.07 between two runs of the earlier answer eval, so smaller gaps are noise. `Retrieval p50 ms` includes the compression call, and `RAG tokens / question` includes its tokens. Full tables: [mini_wiki](../../../../results/contextual_compression_mini_wiki.md), [vi_legal](../../../../results/contextual_compression_vi_legal.md).

| Method | mini_wiki correctness | mini_wiki passage tokens | vi_legal correctness | vi_legal passage tokens | RAG tokens / question (mini_wiki / vi_legal) |
|---|---|---|---|---|---|
| `naive_rag` | 0.810 | 769 | 0.575 | 1186 | 641 / 1228 |
| `context_expansion` | 0.860 | 957 | 0.662 | 2651 | 764 / 2526 |
| `contextual_compression` | 0.800 | 96 | 0.562 | 336 | 963 / 1811 |

Compression cuts the passages sent to the generator by 88% on mini_wiki and 72% on vi_legal, with correctness within noise of `naive_rag`. The compression call itself reads every passage, so total tokens per question go up, not down, and it adds about 1 s at p50.
