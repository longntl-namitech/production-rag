<div align="center">

# Parse and chunk

**Files to Markdown with pip-only parsers, then four ways to split the text.**

</div>

<p align="center"><img src="../../../../docs/diagrams/methods/parse_and_chunk.svg" alt="Files are parsed to Markdown with one library per format, chunked by a fixed, recursive, markdown or semantic strategy, and indexed with a dense and BM25 vector per chunk." width="100%"></p>

| | |
|---|---|
| **Stage** | Ingest |
| **Extra** | `parse` for PDF, Office and HTML (Markdown needs none); `local-models` for dense indexing |
| **LLM** | none |
| **Eval variants** | `chunk_recursive_800`, `chunk_recursive_800_o200`, `chunk_recursive_400`, `chunk_semantic` |
| **Headline** | Parsing token recall 0.954 and precision 0.959 over 15 files; fixed 800-character chunks are best or tied on nDCG@10 on both sets |

## When to use
- Your documents are files (PDF, Word, slides, spreadsheets, HTML, Markdown) and not plain text.
- You want to compare how the text is split before changing the retriever.

## How it works
Ingest has two jobs: get the text out of the file with its structure intact, and cut it into passages that a retriever can match and an LLM can read. Every format is first converted to Markdown, so headings, lists and tables survive in one plain-text form that every chunker can handle.

### Parsing to Markdown
The format is chosen from the file extension, and each format has its own pip-installable library. No OCR, no layout model, no GPU.
- PDF (`pdfplumber`): tables are detected on each page and written as Markdown tables, and the running text is taken from outside the table areas, so table cells are not repeated as loose text. Letters are joined into words with a tight spacing tolerance, because the default merged words in tightly set papers ("ofthe").
- DOCX (`python-docx`): paragraphs and tables are read in document order, so a table stays where it was. The Title style becomes `#`, "Heading N" styles become N levels of `#`, and bullet and numbered list styles become Markdown lists.
- PPTX (`python-pptx`): each slide becomes a `##` section named after its title (or "Slide N"). Text boxes, grouped shapes and tables are read, and indented bullets keep their level.
- XLSX (`openpyxl`): each sheet becomes a `##` section holding one Markdown table. Cells give their computed values, not formulas, and empty rows and columns are dropped.
- HTML (`beautifulsoup4`, `markdownify`): scripts, styles and `noscript` blocks are removed before the conversion, and runs of blank lines are collapsed.
- Markdown is read as is.

### Failures are per file
- A file in an unsupported format is skipped with the reason, and a file that fails to parse is reported as failed. Neither stops the other files from being indexed.
- A PDF whose pages carry no characters (a scan with no text layer) is reported as failed with `no_text`, so it never enters the index as an empty document.
- A missing parser library is a setup problem, not a file problem, so it stops the run.

### Document title
- The first Markdown heading becomes the document's title, or the file name when there is none. The title is embedded with every chunk of the document.

### Chunking strategies
All four cut to a maximum size in characters; they differ in where they prefer to cut.
- `fixed`: words are packed one after another until the next would pass the size. Simple and structure-blind; it is the [`naive_rag`](../naive_rag/README.md) baseline.
- `recursive`: cut at the largest boundary that works. The text is split on blank lines (paragraphs); any piece still too long is split on line breaks, then on sentence ends, then on spaces, and only a piece with none of these is hard-cut. The pieces are then packed back together up to the size. Paragraphs stay whole when they fit.
- `markdown`: the text is first split into sections at headings (ignoring `#` lines inside code blocks), and each section is chunked recursively. Every chunk is prefixed with its heading path, for example `Staff handbook > Leave`, so a chunk cut from deep in a document still says what it is about. If the full path would leave under 100 characters of room for text, only the last heading is used.
- `semantic`: cut where the topic changes. See below.

### Overlap
- `recursive` and `markdown` can repeat the end of each chunk at the start of the next, so a sentence near a boundary appears with its context on both sides. The repeated tail starts on a word boundary, and room for it is reserved in advance so a chunk never passes the size.
- The cost is more chunks to embed and store, and the same text returned twice. `fixed` and `semantic` do not overlap.

### Semantic chunking
- The text is split into sentences (after `.`, `!` or `?`, and at every line break), and each sentence is embedded with the index's own embedder. No LLM.
- The distance between each pair of neighbouring sentences (1 minus cosine similarity) is computed. Within each document, the largest 5% of these distances (95th percentile and above) are taken as topic changes, and a new chunk starts there.
- A topic change does not end a chunk shorter than 100 characters, so one odd sentence does not make a tiny chunk. A chunk also ends when the next sentence would take it past 800 characters, and a single sentence longer than that is cut recursively.
- A last chunk under 100 characters is joined to the one before it when they fit together in 800.
- The threshold is relative to each document, so it adapts to how much that document's sentences vary, with no global distance to tune. The cost is one embedding per sentence at index time, on top of the chunk embeddings.

### Indexing
- Each chunk is stored with a dense vector and BM25 vectors, the same layout as every other method, so any retriever in the repo can search it.
- Each eval variant (`chunk_recursive_800`, `chunk_recursive_800_o200`, `chunk_recursive_400`, `chunk_semantic`) searches its own collection built with its own chunker, size and overlap, all with dense retrieval, so chunking is the only difference between them.

Code: [`parsers.py`](parsers.py), [`pipeline.py`](pipeline.py), [`chunking.py`](../../core/chunking.py), [`semantic_chunking.py`](../../core/semantic_chunking.py).

## Formats left out
- `.doc`, `.ppt`, `.xls`: legacy Office binary formats, convert them with LibreOffice or similar first.
- `.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`: images need OCR (for example Tesseract).
- `.csv`, `.txt`, `.odt`, `.ods`, `.odp`, `.epub`, `.rtf`: not in the first release.
- Inside the supported formats, images, charts and embedded objects are not extracted, and a scanned PDF gives no text.

## Run

```bash
uv run --extra local-models python -m production_rag.methods.parse_and_chunk.example
uv run --extra local-models --extra parse python -m production_rag.methods.parse_and_chunk.example
```

The first run parses only the Markdown sample and tells you to install the `parse` extra for the HTML one. Pass file paths as arguments to parse your own files. No LLM is called.

## Results

### Parsing quality

Run on 2026-11-12 on 15 public documents. Full tables: [`results/parse_quality.md`](../../../../results/parse_quality.md).

The metric is token recall and token precision: text is NFKC-normalised and casefolded, tokens are `\w+` matches, and both scores are multiset overlaps against a reference. Order and layout are not scored. The 7 arXiv PDFs are scored against the [py-pdf/benchmarks](https://github.com/py-pdf/benchmarks) ground truth. The docx, pptx, xlsx and html references are docling's own output, so for those files the score is agreement with another converter, not with a human transcription.

| Format | Files | Failed | Token recall | Token precision | p50 ms |
|---|---|---|---|---|---|
| pdf | 7 | 0 | 0.982 | 0.920 | 502 |
| docx | 4 | 0 | 0.989 | 1.000 | 4 |
| pptx | 1 | 0 | 0.848 | 0.989 | 134 |
| xlsx | 1 | 0 | 0.629 | 0.993 | 159 |
| html | 2 | 0 | 1.000 | 0.982 | 28 |
| all | 15 | 0 | 0.954 | 0.959 | 235 |

The `all` row is a mean over files, so the 7 PDFs weigh more than the other formats.

| Document | Format | Licence | Token recall | Token precision | Parse ms |
|---|---|---|---|---|---|
| `arxiv-1601.03642v1` | pdf | CC BY 4.0 | 0.992 | 0.981 | 235 |
| `arxiv-2201.00021v3` | pdf | CC BY 4.0 | 0.968 | 0.903 | 548 |
| `arxiv-2201.00022v2` | pdf | CC BY 4.0 | 0.978 | 0.709 | 502 |
| `arxiv-2201.00029v1` | pdf | CC BY 4.0 | 0.990 | 0.989 | 265 |
| `arxiv-2201.00069v1` | pdf | CC BY 4.0 | 0.975 | 0.928 | 446 |
| `arxiv-2201.00214v1` | pdf | CC BY 4.0 | 0.988 | 0.977 | 11765 |
| `arxiv-1602.06541v2` | pdf | CC BY-SA 4.0 | 0.979 | 0.951 | 574 |
| `word_sample.docx` | docx | MIT (docling test fixture) | 0.956 | 1.000 | 520 |
| `lorem_ipsum.docx` | docx | MIT (docling test fixture) | 1.000 | 1.000 | 1 |
| `unit_test_headers.docx` | docx | MIT (docling test fixture) | 1.000 | 1.000 | 3 |
| `word_tables.docx` | docx | MIT (docling test fixture) | 1.000 | 1.000 | 4 |
| `powerpoint_sample.pptx` | pptx | MIT (docling test fixture) | 0.848 | 0.989 | 134 |
| `xlsx_01.xlsx` | xlsx | MIT (docling test fixture) | 0.629 | 0.993 | 159 |
| `example_01.html` | html | MIT (docling test fixture) | 1.000 | 0.964 | 55 |
| `table_01.html` | html | MIT (docling test fixture) | 1.000 | 1.000 | 2 |

- The xlsx (0.629) and pptx (0.848) recall gaps come from the reference side: docling's Markdown repeats chart data series as extra tables, copies merged-cell values into every spanned cell and adds list markers. This parser emits each cell value once.
- Some PDF reference text carries LaTeX-style markup (for example `NH_3`) that the `\w+` tokeniser keeps as one token, which lowers PDF recall slightly.
- The PDF parser uses pdfplumber with `x_tolerance=1`, because the default merged words in tightly set papers.
- Licences: the arXiv papers are CC BY 4.0, except `arxiv-1602.06541v2` (CC BY-SA 4.0). The docling fixtures are MIT. The py-pdf/benchmarks ground truth is BSD-3-Clause.

### Chunking

Retrieval only, run on 2026-11-12. Each variant searches its own collection with dense retrieval only (`jinaai/jina-embeddings-v5-text-nano-retrieval`), so chunking is the only difference. A document counts once, at its best chunk, so recall@100 counts the distinct documents in the top 100 chunks and smaller chunks are penalised by construction. The `naive_rag` row is fixed 800-character chunks with no overlap. Full tables: [SciFact](../../../../results/scifact_chunking.md), [TVPL](../../../../results/tvpl_chunking.md). The other rows in the root README are untouched.

**SciFact** (300 queries, 5,183 documents)

| Collection | Chunker | Size | Overlap | Chunks | Mean chars |
|---|---|---|---|---|---|
| `eval-scifact-c800` | fixed | 800 | 0 | 11805 | 615 |
| `eval-scifact-r800` | recursive | 800 | 0 | 12315 | 589 |
| `eval-scifact-r800o200` | recursive | 800 | 200 | 16143 | 583 |
| `eval-scifact-r400` | recursive | 400 | 0 | 24724 | 293 |

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms | Rescue | Damage |
|---|---|---|---|---|---|---|---|---|
| `naive_rag` | 0.875 | 0.962 | 0.715 | 0.751 | 20 | 27 |  |  |
| `chunk_recursive_800` | 0.878 | 0.958 | 0.715 | 0.750 | 22 | 27 |  |  |
| `chunk_recursive_800_o200` | 0.870 | 0.948 | 0.717 | 0.750 | 22 | 28 |  |  |
| `chunk_recursive_400` | 0.871 | 0.947 | 0.706 | 0.743 | 21 | 27 |  |  |

**TVPL** (1,000 sampled queries, 10,576 documents)

| Collection | Chunker | Size | Overlap | Chunks | Mean chars |
|---|---|---|---|---|---|
| `eval-tvpl-c800` | fixed | 800 | 0 | 17726 | 559 |
| `eval-tvpl-r800` | recursive | 800 | 0 | 18556 | 534 |
| `eval-tvpl-r800o200` | recursive | 800 | 200 | 23813 | 525 |
| `eval-tvpl-r400` | recursive | 400 | 0 | 35277 | 281 |

| Method | recall@10 | recall@100 | mrr@10 | ndcg@10 | p50 ms | p95 ms | Rescue | Damage |
|---|---|---|---|---|---|---|---|---|
| `naive_rag` | 0.917 | 0.977 | 0.793 | 0.815 | 20 | 28 |  |  |
| `chunk_recursive_800` | 0.914 | 0.976 | 0.787 | 0.810 | 22 | 28 |  |  |
| `chunk_recursive_800_o200` | 0.909 | 0.970 | 0.781 | 0.802 | 22 | 26 |  |  |
| `chunk_recursive_400` | 0.905 | 0.969 | 0.770 | 0.794 | 22 | 26 |  |  |

- On both sets fixed 800 (`naive_rag`) is best or tied on nDCG@10: 0.751 against 0.750, 0.750 and 0.743 on SciFact, and 0.815 against 0.810, 0.802 and 0.794 on TVPL.
- A 200-character overlap does not help: `chunk_recursive_800_o200` against `chunk_recursive_800` is 0.750 against 0.750 on SciFact and 0.802 against 0.810 on TVPL.
- `chunk_recursive_400` has the lowest nDCG@10 on both sets.
- The `markdown` (heading-aware) strategy has no number here because neither set has Markdown headings. In the example, `index_files` uses the first heading as the title, so an indexed chunk carries it both as its title and in its heading path.
- Eval collections are reused when the stored point count matches, so delete the collection after changing chunking code.
- Chunking is compared on retrieval only. Answer metrics are not run, because the answer corpora are short passages; that is a roadmap item.

### Semantic chunking

Source: the sentence-embedding breakpoint method described by Greg Kamradt in "5 Levels of Text Splitting" (2023). Own implementation, no code copied. Settings, fixed before the run and not tuned on the eval queries: breakpoint at the 95th percentile of a document's sentence distances, 100 characters minimum, 800 maximum. The minimum was added after a check of chunk sizes on 25 documents per dataset showed many tiny chunks (14 of 61 on TVPL were under 100 characters, the smallest 2). The baseline is `chunk_recursive_800`, dense retrieval on both.

Run 2026-11-13, no LLM. Full tables: [SciFact](../../../../results/scifact_semantic.md), [TVPL](../../../../results/tvpl_semantic.md).

| Method | Chunks | Mean chars | recall@10 | recall@100 | mrr@10 | ndcg@10 |
|---|---|---|---|---|---|---|
| SciFact `chunk_recursive_800` | 12315 | 589 | 0.878 | 0.958 | 0.715 | 0.750 |
| SciFact `chunk_semantic` | 14618 | 496 | 0.869 | 0.958 | 0.717 | 0.750 |
| TVPL `chunk_recursive_800` | 18556 | 534 | 0.914 | 0.976 | 0.786 | 0.809 |
| TVPL `chunk_semantic` | 22027 | 450 | 0.908 | 0.972 | 0.778 | 0.801 |

Semantic chunking ties recursive on SciFact and is 0.008 nDCG@10 below it on TVPL, with 19% more chunks to embed and store on both.
