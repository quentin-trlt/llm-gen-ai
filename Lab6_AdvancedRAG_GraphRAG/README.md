# Lab 6 — Advanced RAG and GraphRAG (student edition)

Build on Lab 5's ingestion → retrieval → grounded generation → evaluation pipeline. Compare
dense retrieval with hybrid search and graph-guided retrieval, then inspect whether each
configuration returns evidence that actually supports its answer.

This is a small Python repository, not a notebook. Choose Ollama (local) or Google Cloud
Vertex AI. The same provider interface is used for embeddings, answer generation, and optional
graph extraction.

Printable student guide: [Lab_6.pdf](Lab_6.pdf) and [Lab_6.docx](Lab_6.docx).

## Learning outcomes

1. Explain which query failures dense retrieval, sparse retrieval, hybrid fusion, and graph
   traversal can address.
2. Build a provenance-preserving entity/relation graph from source passages.
3. Compare dense, hybrid, and graph-assisted retrieval on the same labeled questions.
4. Evaluate retrieval, answer grounding, latency, and cost proxies without treating any
   single score as proof of quality.
5. Explain when graph construction and maintenance are worth their added complexity.

## Repository map

~~~text
src/lab06/
  config.py          provider, OCR, and experiment settings
  data.py            resumable download of the 24-paper technical corpus
  providers.py       Ollama and Vertex adapters
  indexing.py        PyMuPDF PDF/OCR loading, chunking, embeddings, persistence
  retrieve.py        dense, BM25-style sparse, and RRF retrieval
  graph.py           triple extraction, provenance graph, local traversal
  generate.py        grounded prompts and citations
  rag_pipeline.py    dense / hybrid / graph query workflows
  evaluation.py      retrieval and citation-support proxy metrics
  ragas_eval.py      optional Ragas faithfulness evaluation
  cli.py             command line entry point
data/corpus/         small fictional transit corpus for controlled graph exercises
data/pdf_sources.json  manifest of 24 technical papers hosted on arXiv
data/graph_seed.json deterministic graph facts for comparison
examples/            labeled evaluation cases and run configuration template
~~~

## 1. Set up one provider

Python 3.11 or 3.12 is recommended.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
~~~

Windows PowerShell:

~~~powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
~~~

### Ollama (local)

Install and start Ollama. Pull a chat model and an embedding model:

~~~bash
ollama pull qwen3:4b
ollama pull nomic-embed-text
~~~

Install the project and configure the defaults in src/lab06/config.py:

~~~bash
python -m pip install -e .
~~~

Set LLM_PROVIDER to ollama and check the chat model, embedding model, and base URL. An
environment variable with the same name overrides the file setting. The generation model
needs to follow JSON instructions well for graph extraction; use a larger model if the
assigned hardware allows it. A hosted notebook or remote VM cannot reach your laptop's
localhost.

### Google Cloud Vertex AI

Use the project, model, and region assigned by the instructor. The project needs billing,
the Vertex AI API, and access to both generation and embedding models.

~~~bash
python -m pip install -e ".[vertex]"
gcloud auth application-default login
~~~

Set LLM_PROVIDER to vertex plus VERTEX_PROJECT_ID, VERTEX_LOCATION, VERTEX_MODEL, and
VERTEX_EMBED_MODEL in src/lab06/config.py. The embedding model and generation model are
configured separately. Do not add credentials to this repository. Embedding, generation,
graph extraction, and optional LLM evaluation may incur cost.

To install both provider extras, use python -m pip install -e ".[all]".

### Install Tesseract for OCR

PyMuPDF uses the Tesseract OCR engine when a PDF page has little or no selectable text. The
Python package is installed with the base lab dependencies; Tesseract and its English language
data are separate system packages.

macOS with Homebrew:

~~~bash
brew install tesseract
~~~

Ubuntu or Debian:

~~~bash
sudo apt-get update
sudo apt-get install tesseract-ocr tesseract-ocr-eng
~~~

The loader extracts normal PDF text first and runs PyMuPDF OCR on pages below the configured
text threshold. OCR is much slower than ordinary text extraction. Scanned pages need Tesseract
and language data; OCR can misread equations, tables, and low-quality scans.

## 2. Run the baseline

From the repository root:

~~~bash
lab6 index --data data/corpus --index artifacts/index.json
lab6 query "Which organization operates Route Blue?" --mode dense
~~~

Inspect each returned passage and its source citation. Then try the same query with
--mode hybrid and --mode graph. A missing or weak result is useful evidence: write down
whether the failure came from ingestion, indexing, retrieval, graph coverage, or generation.

## 3. Download and ingest the technical PDF collection

The lab includes a manifest of 24 technical research papers on transformers, retrieval,
GraphRAG, evaluation, and tool-using systems. The downloader is resumable, sequential, and
records each file's URL, status, size, and SHA-256 checksum.

~~~bash
lab6 get-data --output data/pdfs
~~~

If a paper download fails, inspect the reported URL and rerun the same command; valid files
are skipped. PDFs are downloaded to your local working copy and are not included in the lab
repository or submission.

Index a bounded sample from every paper:

~~~bash
lab6 index --data data/pdfs --index artifacts/papers_index.json \
  --max-pages 3 --max-chunks 240 --max-chunks-per-source 10
~~~

The default configuration reads at most three pages per PDF and ten chunks per source to
keep model calls manageable while giving all 24 papers a chance to appear. Read indexing
warnings and inspect source coverage. OCR is used where native text is missing or too short;
each chunk records whether OCR supplied its text. The data/pdfs/download_manifest.json file
records download checksums.

Build a graph from the technical-paper index and compare the same queries across modes:

~~~bash
lab6 graph-build --extract --index artifacts/papers_index.json \
  --output artifacts/papers_graph.json
lab6 evaluate --cases examples/pdf_eval_cases.json \
  --index artifacts/papers_index.json --graph artifacts/papers_graph.json \
  --modes dense hybrid graph --top-k 4 \
  --output artifacts/papers_evaluation.json
~~~

The seed graph in data/graph_seed.json belongs to the fictional Northstar corpus. Use it
with data/corpus/ for the controlled traversal exercise. Use the graph built from papers with
the downloaded-paper index; those index and graph pairs are not interchangeable.

Downloading public papers does not grant permission to redistribute them. Keep the PDFs
local, follow their source terms, and submit the link/checksum manifest rather than the PDFs.

## 4. Complete the exercises

The scaffold marks the required functions with TODO. Keep their signatures and documented
contracts. The interface, providers, data loading, persistence, CLI, dense retrieval, and
grounded answer formatting are supplied.

| Step | File and function | Task | Inspect |
|---|---|---|---|
| 1 | retrieve.py: sparse_search | Implement BM25-style keyword retrieval over indexed chunks | Exact names and route codes that dense search may miss |
| 2 | retrieve.py: reciprocal_rank_fusion | Merge dense and sparse rankings using RRF; deduplicate by chunk ID | Rank changes, not raw-score averaging |
| 3 | graph.py: extract_triples | Ask the selected model for validated subject–relation–object facts with evidence IDs | Extraction errors, unsupported facts, and provenance |
| 4 | graph.py: graph_retrieve | Match query entities, traverse bounded graph paths, and return source chunks | Multi-hop paths and the evidence behind each edge |
| 5 | rag_pipeline.py: run | Compare dense, hybrid, and graph evidence through one interface | Same questions, top-k, corpus, generation model |

The supplied data/graph_seed.json is a deterministic reference graph for the fictional
Northstar corpus. Use it first to debug traversal independently of model extraction. Then
build an extracted graph and compare its coverage with the seed.

Build the seed graph:

~~~bash
lab6 graph-build --seed data/graph_seed.json --output artifacts/graph.json
~~~

Build a graph from the indexed passages (uses the selected LLM):

~~~bash
lab6 graph-build --extract --index artifacts/index.json --output artifacts/graph-extracted.json
~~~

Graph extraction is bounded by MAX_GRAPH_CHUNKS. Review the JSON graph before querying;
the model can omit relations, normalize names inconsistently, or invent an edge. Keep the
supporting chunk IDs and source text attached to every accepted edge.

## 5. Compare retrieval and evaluate

Run the same labeled questions for all modes:

~~~bash
lab6 evaluate --cases examples/eval_cases.json --index artifacts/index.json \
  --graph artifacts/graph.json --modes dense hybrid graph --top-k 4 \
  --output artifacts/evaluation.json
~~~

The report includes source-hit@k, reciprocal rank, graph entity coverage when a graph is
loaded, answer keyword match, valid citation presence, latency, and retrieved evidence.
These are teaching proxies. A source hit does not
show that the specific passage supports the answer; a citation can exist and still be attached
to the wrong claim. Manually audit at least five answers, including one unanswerable question
and one relationship question. Report cases where the metric and your judgment disagree.

### Optional Ragas check

Ragas is an optional second evaluator for faithfulness. It uses an LLM judge and adds model
calls. Install the optional extra after the core comparison:

~~~bash
python -m pip install -e ".[ragas]"
lab6 ragas --cases examples/eval_cases.json --index artifacts/index.json --mode hybrid
~~~

The adapter uses the same configured route: the local Ollama OpenAI-compatible endpoint or
Vertex through LiteLLM and Application Default Credentials. Keep the evaluator model fixed
when comparing retrieval modes. Ragas scores are model judgments, not ground truth. Compare
at least two scored examples with your own evidence audit. See docs/EVALUATION.md for the
metric definitions and framework comparison.

## 6. Deliverables

Submit your completed src/lab06 modules, a reproducible REPORT.md based on
REPORT_TEMPLATE.md, artifacts/papers_evaluation.json, artifacts/papers_graph.json, and
data/pdfs/download_manifest.json. Include provider/model names, corpus and index settings,
OCR/page/chunk limits, and a short manual evidence audit. The compact evaluation.json and
graph.json can additionally document the controlled Northstar comparison.

The report must compare at least two retrieval modes on the same technical-paper questions,
explain one improvement and one regression, inspect at least five answer/evidence pairs,
discuss one unanswerable case, and state metric limits. Include cost/latency observations without
claiming one run is a stable benchmark. Never submit .env, credentials, local model files,
or virtual environments.

## Suggested 3-hour schedule

| Time | Work |
|---|---|
| 0:00–0:20 | Configure a provider; inspect the small corpus and baseline |
| 0:20–0:40 | Download the 24-paper manifest and inspect checksums |
| 0:40–1:05 | Index a bounded PDF sample; inspect OCR and source coverage |
| 1:05–1:35 | BM25-style retrieval and RRF hybrid search |
| 1:35–2:05 | Implement graph extraction and traversal using the seed graph |
| 2:05–2:40 | Build a technical-paper graph; compare modes and audit evidence |
| 2:40–3:00 | Save report and manifests; discuss limitations |

If provider setup takes longer, start with the seed graph and supplied baseline index, then
run generation and extraction when the provider is available.

## Troubleshooting

- Ollama connection refused: start Ollama and confirm OLLAMA_BASE_URL; pull both models.
- Vertex permission/model error: verify project, region, billing, API, and access to both
  model types. Client construction alone is not a successful smoke test.
- Embedding mismatch: rebuild after changing provider, embedding model, region, source files,
  chunk size, or chunk overlap.
- No graph results: build the seed graph, inspect entity spellings, and check edge provenance.
- Malformed extracted JSON: retry with a capable model or use the seed while documenting
  extraction failure. Do not silently accept malformed or unsupported edges.
- OCR errors or empty text: install Tesseract and English language data; inspect OCR warnings
  and compare recognized text with the PDF page.
- Slow indexing: keep the three-page and ten-chunk-per-source caps, or lower them for a first
  run. Vertex embeddings can incur charges.
- Latency/cost: lower MAX_GRAPH_CHUNKS, use the small corpus, and keep limits fixed across runs.

Provider references: [Ollama API](https://docs.ollama.com/api) and
[Google Gen AI Python SDK](https://googleapis.github.io/python-genai/).
OCR references: [PyMuPDF OCR guide](https://pymupdf.readthedocs.io/en/latest/ocr/index.html)
and [Tesseract documentation](https://tesseract-ocr.github.io/).
