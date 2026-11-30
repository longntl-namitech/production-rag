<div align="center">

# Fact check

**Claims from a statement, evidence per claim, a verdict per claim.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/fact_check.svg" alt="A statement is split into up to 5 claims by an LLM, evidence is retrieved for each claim, an LLM labels each claim supported, refuted or unverified, and the labels are aggregated into one statement label." width="100%"></p>

| | |
|---|---|
| **Stage** | Verify |
| **Extra** | `local-models` for the default hybrid evidence search (`base="bm25"` works without it) |
| **LLM** | `OPENAI_API_KEY` (model `OPENAI_MODEL`, default `gpt-5.4-nano`) |
| **Eval variants** | own eval, `production_rag.methods.fact_check.eval` |
| **Compare with** | the citation-checking use case of the decision-models post by Aurimas Griciunas (does a source support, contradict or not address a claim) is this method: `supported`, `refuted`, `unverified` |
| **Headline** | Accuracy 0.703 and 0.740 over two runs on 300 SciFact claims; refuted recall 0.375 in run 1 |

## When to use
- A statement (an answer, a message, a paragraph) must be checked against a document collection, and it may mix several facts.

## How it works
A statement can mix several facts, some right and some wrong. Judging it as a whole hides which part fails, and one search for the whole statement may find evidence for only one fact. Fact check splits the statement into single claims, finds evidence for each claim separately, judges each one, then combines the claim labels into one statement label.

### Claim extraction
- One LLM call lists up to 5 checkable claims, one fact per claim. Each claim is made self-contained: names and numbers spelled out, no pronouns, so it can be searched and judged without the rest of the statement. The output is capped at 512 tokens.
- Opinions, questions, greetings and promises are skipped. When nothing is checkable, the list is empty.
- Each claim comes with a short search query written for finding evidence; a claim without one is searched by its own text. Blank and duplicate claims (ignoring case) are dropped.
- If the extraction reply is unusable, the statement gets no label and an error; no claim is checked.

### Evidence retrieval
- Each claim's query is searched on its own, by default the top 5 of `hybrid_weighted_rrf`; any variant can be used. Claims are checked in parallel.
- Searching per claim means each fact gets its own top 5, rather than the facts competing for one result list.

### Verdict per claim
- One LLM call per claim labels it from the retrieved passages only, not from what the model knows: `supported` (the passages state or directly imply it), `refuted` (they state something incompatible, including the opposite direction of an effect) or `unverified` (they do not settle it or are about something else). The model is told to judge the claim as written, not a nearby claim, and gives a one-sentence reason. The output is capped at 256 tokens.
- No evidence means `unverified` with no LLM call.
- A verdict the model cannot give cleanly (not valid, a label outside the three, cut at the cap, or a failed call) or a failed retrieval leaves the claim with no label and an error. In the eval such a verdict is `failed` and is never scored as `unverified`.

### Aggregation
- Any `refuted` claim makes the statement `refuted`, else any `unverified` claim makes it `unverified`, else it is `supported`. One wrong fact is enough to make a statement wrong, and a statement is only `supported` when every claim is.
- A statement with no checkable claim is `not_relevant`.
- In this statement label only, a claim with no label counts as `unverified`; the claim itself keeps its error.

Code: [`claims.py`](claims.py), [`verdict.py`](verdict.py), [`pipeline.py`](pipeline.py).

## Production lessons
- Claims are extracted first, so a statement that mixes facts gets one verdict per claim.
- One refuted claim makes the whole statement refuted.
- In production a verdict below a confidence threshold was downgraded to `unverified`. That is not done here, because the chat API gives no calibrated probability.

## Run

```bash
uv run --extra local-models python -m production_rag.methods.fact_check.example
```

Without `OPENAI_API_KEY` the example prints the evidence for two claims and stops.

## Results

300 SciFact dev claims against 5,183 abstracts, `gpt-5.4-nano`, base `hybrid_weighted_rrf`, k = 5, run on 2026-11-12. The eval gives verdicts only: each claim is judged as given, with no claim extraction. No model acts as a judge, because the labels are gold. Full tables: [`results/fact_check_scifact.md`](../../../../results/fact_check_scifact.md). The tables below are from run 1.

The dev split has 124 supported, 64 refuted and 112 no-evidence claims. Failed items are excluded from accuracy, precision and recall.

| Label | Gold | Predicted | Correct | Precision | Recall |
|---|---|---|---|---|---|
| supported | 124 | 118 | 93 | 0.788 | 0.750 |
| refuted | 64 | 39 | 24 | 0.615 | 0.375 |
| unverified | 112 | 143 | 94 | 0.657 | 0.839 |

Accuracy 0.703 on 300 claims, 0 failed, unverified 47.7%. On the 188 supported or refuted claims, the gold abstract is in the top 5 for 180 (95.7%); accuracy 0.639 when found (115/180), 0.250 when not (2/8).

| Gold \ predicted | supported | refuted | unverified | failed |
|---|---|---|---|---|
| supported | 93 | 7 | 24 | 0 |
| refuted | 15 | 24 | 25 | 0 |
| unverified | 10 | 8 | 94 | 0 |

### Run-to-run

Two full runs gave accuracy 0.703 and 0.740, with the same label on 89.3% of the 300 claims ([`results/fact_check_scifact_runs.md`](../../../../results/fact_check_scifact_runs.md)). Differences inside that spread are not evidence.

| Run | Date | Model | Base | k | Claims | Accuracy |
|---|---|---|---|---|---|---|
| A | 2026-11-12 | gpt-5.4-nano | hybrid_weighted_rrf | 5 | 300 | 0.703 |
| B | 2026-11-12 | gpt-5.4-nano | hybrid_weighted_rrf | 5 | 300 | 0.740 |

### Notes

- Refuted recall is the weakest (0.375 in run 1): 25 of the 64 refuted claims got `unverified`.
- SciFact's NOT ENOUGH INFO label is scored as `unverified`.
- Evidence comes from open retrieval over 5,183 abstracts, so a claim can miss its gold abstract. On the 188 supported or refuted claims (not the 112 unverified ones), the gold abstract is in the top 5 for 180 (95.7%); accuracy is 0.639 when it is found (115/180) and 0.250 when not (2/8).
- `not_relevant` cannot occur on single claims, so it is not scored.
- SciFact claims are CC BY-NC 2.0 (non-commercial) per the `allenai/scifact` card. They are downloaded at runtime from allenai's release tarball and not stored in the repo.
