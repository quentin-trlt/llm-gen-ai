# Lab 6 report: Advanced RAG and GraphRAG

## Run configuration

- Provider: Ollama 0.19.0, local (`http://localhost:11434`).
- Generation model: `llama3.2` (3B), set through the `OLLAMA_MODEL` environment variable. The
  configured default `qwen3:4b` could not be pulled because the disk ran out of space, so every run
  below uses `llama3.2` for answers and graph extraction.
- Embedding model: `nomic-embed-text` (768 dimensions).
- Corpus files and chunk settings: 24 arXiv PDFs from `data/pdf_sources.json` (24 downloaded, 0
  failed, SHA-256 checksums in `data/pdfs/download_manifest.json`). Chunks of 420 words with a
  60-word overlap, the first 3 pages of each PDF, at most 10 chunks per source and 240 in total.
  This gives 165 chunks, and all 24 sources are represented. The Northstar corpus (`data/corpus/`,
  5 files) gives 5 chunks with the same settings.
- OCR: enabled in the configuration, but Tesseract is not installed. Every indexed page had enough
  native text, so no chunk is marked `ocr_used`. The only indexing warnings are the 24 "indexed
  first 3 of N pages" notices.
- Retrieval modes and top-k: dense, hybrid (dense + BM25, RRF with k = 60, 12 candidates per
  list) and graph (entity match, at most 2 hops). top-k = 4 for every mode.
- Graph source: `artifacts/papers_graph.json` was extracted by the model from 40 source-balanced
  chunks (`MAX_GRAPH_CHUNKS = 40`). For Northstar, `artifacts/graph.json` was built from
  `data/graph_seed.json`, and `artifacts/graph-extracted.json` was extracted from the 5 chunks.
- Date and environment: 2026-11-18, macOS (Darwin 24.1, Apple Silicon laptop), Python 3.12.3.

Commands, run from the repository root with `OLLAMA_MODEL=llama3.2`:

~~~bash
lab6 get-data --output data/pdfs
lab6 index --data data/pdfs --index artifacts/papers_index.json \
  --max-pages 3 --max-chunks 240 --max-chunks-per-source 10
lab6 graph-build --extract --index artifacts/papers_index.json --output artifacts/papers_graph.json
lab6 evaluate --cases examples/pdf_eval_cases.json --index artifacts/papers_index.json \
  --graph artifacts/papers_graph.json --modes dense hybrid graph --top-k 4 \
  --output artifacts/papers_evaluation.json

lab6 index --data data/corpus --index artifacts/index.json
lab6 graph-build --seed data/graph_seed.json --output artifacts/graph.json
lab6 graph-build --extract --index artifacts/index.json --output artifacts/graph-extracted.json
lab6 evaluate --cases examples/eval_cases.json --index artifacts/index.json \
  --graph artifacts/graph.json --modes dense hybrid graph --top-k 4 --output artifacts/evaluation.json
lab6 evaluate --cases examples/eval_cases.json --index artifacts/index.json \
  --graph artifacts/graph-extracted.json --modes graph --top-k 4 \
  --output artifacts/evaluation-extracted.json
~~~

`tests/test_retrieval.py` holds offline unit tests for BM25, RRF, seed-graph traversal,
extraction parsing and the shared `run` schema. Run them with `python -m pytest tests`.

## Questions and experiment design

The technical-paper set (`examples/pdf_eval_cases.json`) has six questions. Five can be answered
from the corpus, and each of those points to one gold source: the original RAG paper
(`2005.11401v1.pdf`), From Local to Global GraphRAG (`2404.16130.pdf`), RAPTOR (`2401.18059.pdf`),
Query2doc (`2303.07678.pdf`) and ARES (`2311.09476.pdf`). The sixth asks for a cafeteria menu that
no document mentions. Every case also comes with reference keywords for the answer.

The Northstar set (`examples/eval_cases.json`) has seven questions. Two are single-fact lookups and
two ask about relationships. Two more have a negation as the right answer ("not stated", "does not
claim"), and the last is the same cafeteria question. Each case lists its gold sources and graph
entities.

Inside each comparison I changed only the retrieval mode. Corpus, index, embedding model,
generation model (temperature 0), prompt, top-k and questions stayed the same. The run on the
extracted Northstar graph is an extra graph-mode run: same index, different graph.

## Quantitative comparison

Technical papers, `artifacts/papers_evaluation.json`:

| Mode | Source-hit@4 | MRR | Keyword pass rate | Valid citation rate | Loose citation rate | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 3/5 | 0.467 | 3/6 | 0/6 | 0/6 | 23.2 s |
| Hybrid | 4/5 | 0.800 | 4/6 | 0/6 | 1/6 | 28.4 s |
| Graph | 3/5 | 0.600 | 2/6 | 0/6 | 2/6 | 12.4 s |

Northstar corpus, `artifacts/evaluation.json` (seed graph) and `artifacts/evaluation-extracted.json`:

| Mode | Source-hit@4 | MRR | Keyword pass rate | Valid citation rate | Loose citation rate | Graph entity coverage | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 6/6 | 0.889 | 4/7 | 0/7 | 4/7 | n/a | 9.9 s |
| Hybrid | 6/6 | 0.917 | 5/7 | 0/7 | 3/7 | n/a | 8.9 s |
| Graph (seed) | 5/6 | 0.750 | 3/7 | 0/7 | 4/7 | 1.00 | 7.2 s |
| Graph (extracted) | 5/6 | 0.750 | 2/7 | 0/7 | 2/7 | 0.58 | 7.4 s |

Source-hit@k and MRR only use the cases that have gold sources: 5 for the papers, 6 for Northstar.
The unanswerable question has no label, so it drops out of both. Keyword pass rate, valid citation
rate and latency are computed over every case, since every case has keywords. MRR takes the rank of
the first chunk from a gold source and scores a miss as 0. Each question has only one or two gold
sources, so a hit tells you the right paper came back, not that the right passage did.

Two columns say more about the metric than about retrieval:

- Valid citation rate is 0 everywhere. `citation_presence` looks for the exact form `[chunk_id]`,
  but `llama3.2` writes `[chunk_id: "02-routes.md#text-0"]` or `[chunk_id="..."]`. The loose
  citation rate is my own addition, not part of the lab code: I checked the saved answers for any
  chunk ID anywhere in the text. It does not check that the ID was retrieved or that the passage
  backs up the claim.
- `keyword_match` needs every keyword to appear. For the unanswerable case the keywords are
  "do not know" and "not in the supplied", and a natural refusal rarely uses both. All three modes
  refused correctly and still failed. The Northstar "NightLink extended" case needs both "does not
  state" and "not stated", and no mode got it.

The latency figures come from one run on a laptop, with the model already loaded after the first
query. Generation takes most of the time, so a longer evidence set or a longer answer costs more
than the choice of retriever. Graph mode looks faster mostly because three of its six paper queries
matched no entity and returned the fixed refusal without calling the LLM (about 0.01 s each).
Everything runs locally, so the only cost is compute time. Indexing the 165 paper chunks took 81 s.
Graph extraction over 40 chunks took 22 min 15 s, roughly 33 s per chunk. The full paper
evaluation (18 queries) took 6 min 24 s.

## Manual evidence audit

| Question | Mode | Claim supported? | Evidence IDs | Failure or strength |
|---|---|---|---|---|
| Which dimensions does ARES evaluate? | Hybrid | Yes | `2311.09476.pdf#p1-0` at rank 1 | The three dimensions match the abstract ("context relevance, answer faithfulness, and answer relevance"). The citation is vague, though. The answer points to "Section 2 of the first evidence text" instead of a chunk ID, and the passage it quotes mixes up the PDF's two columns. |
| Which dimensions does ARES evaluate? | Dense | No | Gold chunk at rank 3, under three RAGChecker chunks (`2408.08067.pdf`) | The answer first says the evidence does not give ARES's dimensions, then lists the right three and credits them to RAGChecker. Source hit is true (MRR 0.33) and the keyword check passes, yet I count the answer as wrong. This is the clearest disagreement between the metrics and my review. |
| What does RAPTOR organize for retrieval? | Hybrid | Partly | `2401.18059.pdf#p3-1`, `#p2-1`, `#p1-0` | Every claim is cited and supported: GMM clustering in p3-1, grouping into cohesive clusters in p2-1, the tree of summarization levels in p1-0. The answer dwells on the clustering algorithm rather than the tree of summaries, which is the actual answer, so the keyword check fails. Accurate and well cited, but off-center. |
| What does RAPTOR organize for retrieval? | Graph | Yes | `2401.18059.pdf#p1-0` (only chunk returned) | The edge `RAPTOR -retrieves from-> tree with differing levels of summarization` led straight to the right passage and the answer is correct. It fails the keyword check because it says "summarization" instead of "summaries", and it gives no chunk ID. |
| How is the City Mobility Office connected to the NightLink pilot? (relationship) | Hybrid | Mostly | `04-nightlink.md`, `01-mobility-plan.md` | The funding chain is right: the Office funds the Program, which funds NightLink. Then the answer says MetroWorks runs NightLink "under a contract with the City Mobility Office". In `02-routes.md` that contract covers Route Blue and Route Green, not NightLink, so the model blended two passages. The keyword check passes because "funds" and "operates" both appear. |
| Same relationship question | Graph (seed) | Partly | `01-mobility-plan.md` (3 edges), `04-nightlink.md` | The traversal found the right two-hop path and the answer cites it. It then adds that MetroWorks "is funded by the Connected Mobility Program", which no passage says, and closes by calling "Unknown" the connection it has just described. Retrieval was good; the unsupported claim came in during generation. |
| Has the NightLink pilot been extended? | Graph (seed) | No | `04-nightlink.md#text-0` at rank 2 | The answer states "The NightLink pilot has not been extended" while quoting "The corpus does not state that the pilot has been extended". A lack of evidence turned into a negative claim. Dense and hybrid gave the right answer: the status is unknown. |
| What is the Route Blue weekday evening end time? | Graph (seed) | No | `02-routes.md#text-0` at rank 1 | The passage says the service "ends at 23:30 on weekdays". The answer says it ends "before 23:30" and calls the time unknown. It passes the keyword check only because "23:30" appears. Retrieval was right, the answer was not. |
| What is the cafeteria menu next Tuesday? (unanswerable) | All | Yes (abstention) | Dense and hybrid: 4 unrelated chunks. Graph: none | Every mode refused in both corpora. Dense and hybrid always return top-k chunks with no score threshold, so the refusal had to come from the LLM. Graph mode matched no entity and returned the fixed refusal before any model call. All three fail the keyword check (see above). |

## Graph quality

The Northstar seed graph has 12 nodes and 11 edges, each citing one chunk. Every labeled Northstar
case gets full entity coverage (1.00), but the graph is far from complete. It has no node for
"Route Green", "Museum Square" or "Central Station", no edge for "City Mobility Office reviews the
evaluation", and nothing about the Route Blue/Route Green contract.

The graph extracted from the same 5 chunks is bigger (31 nodes, 25 edges) and worse: entity
coverage on the labeled cases falls to 0.58. Four seed nodes are missing under their canonical
names: `NightLink pilot`, `electric bus fleet`, `depot charging equipment` and `Riverside depot`.
The model kept leading articles (`the NightLink pilot`, `the electric bus fleet`) and also produced
a bare `NightLink`, so a single entity ends up spread over several nodes. It built compound nodes
like `Route Blue and the NightLink pilot` and `station accessibility upgrades and the NightLink
pilot`, which bury two separate facts in one name. Whole clauses became objects (`the pilot using
wait time, completed trips, and accessibility ...`, `reduce transport emissions by 2030`), and a
vague `City` node appeared. Every edge still carries its chunk ID, so each mistake can be traced
back to its passage.

The paper graph has 340 nodes and 243 edges from the 40 sampled chunks. Three chunks were dropped
because the model returned malformed JSON (`2203.11171v1.pdf#p1-0`, `2404.16130.pdf#p1-0`,
`2405.14831.pdf#p1-0`). The rest survived because `extract_triples` logs a bad reply and moves on
instead of stopping the build. 22 of the 24 papers have at least one edge, and all 243 edges have
chunk provenance. Some duplicates differ only in case (`Automated RAG Evaluation System` /
`automated RAG evaluation system`, `Language models` / `language models`). ARES has five edges,
and several just restate its name (`ARES -describes-> Automated RAG Evaluation System`,
`ARES -proposes-> Automated RAG Retrieval-augmented generation Evaluation System`). A few nodes are
plain junk: a GitHub URL, `by splitting text into chunks (paragraphs)`, `one of the institutions
affiliated with authors of RAGCHECKER`.

One path worked well. `RAPTOR -retrieves from-> tree with differing levels of summarization`
(`2401.18059.pdf#p1-0`) gave graph mode the tightest evidence set of any mode on that question: a
single chunk, and the right one. The GraphRAG question shows the opposite. The graph does contain a
`GraphRAG` node, but the question writes "Graph RAG", so exact string matching finds nothing and
graph mode refuses, while dense and hybrid both rank the gold chunk first. On top of that, the
chunk from that paper sampled for the graph was one of the three lost to malformed JSON. The
"original RAG" question fails for the same reason: no node is called "RAG" or "original RAG".

The seed graph hides the hard part of GraphRAG. It comes with canonical names, one node per real
entity, correct relation labels and perfect provenance, and with it graph mode on Northstar looks
almost as good as dense retrieval. Switch to the extracted graph and, with the same traversal code
and the same questions, coverage drops to 0.58 and the keyword pass rate from 3/7 to 2/7.

## Optional Ragas comparison

I did not run Ragas, for two reasons. The machine had about 260 MB of free disk, not enough for the
`ragas`, `litellm` and `openai` extras and their dependencies. And the only judge available would
have been `llama3.2` (3B), the same model that wrote the answers. A judge that small and that close
to the generator would give scores that look like an independent check without being one, so the
manual audit above stands as the faithfulness evidence for this run. A useful Ragas run would fix a
larger evaluator (`qwen3:4b` or a Vertex model), apply it to all three modes, and compare at least
the ARES dense and NightLink graph cases against the audit table.

## Findings and limitations

Improvement: hybrid retrieval raised paper MRR from 0.467 to 0.800 and source-hit from 3/5 to 4/5.
The gain comes from exact rare terms. On the RAPTOR question, dense retrieval returned no RAPTOR
chunk at all, while BM25 put three of them in the top four. On the ARES question, BM25 moved the
gold chunk from rank 3 to rank 1, and with the right passage on top the answer went from a confused
misattribution to the correct list. On Northstar, hybrid also lifted `02-routes.md` from rank 3
(dense) to rank 2 for the Route Blue question.

Regression: graph mode refused three of the eleven answerable questions across both corpora
(GraphRAG and original RAG on the papers, the 12 percent emissions question on Northstar) because
no graph node appeared word for word in the question. Dense and hybrid found the gold source for two
of those three. When graph mode did retrieve something, the evidence was precise, but the answers
built on it contain the two clearest unsupported claims in the audit: NightLink "has not been
extended" and Route Blue ending "before 23:30".

Unanswerable case: every mode refused the cafeteria question, as it should. The case still shows
that dense and hybrid always pass four chunks to the model, relevant or not, so abstention rests
entirely on the generator. The keyword metric scores all of these correct refusals as failures.

Next change to test: normalize entity names when building the graph (casefold, strip leading
articles, merge case variants, add aliases such as GraphRAG / Graph RAG), and fall back to hybrid
retrieval when no graph entity matches the query. I would also normalize the `[chunk_id: "..."]`
citation form, or tighten the prompt, so that the citation metric measures something real. Each
change should be measured on its own, on the same questions.

Limits: everything here rests on 5 answerable paper questions, 6 labeled Northstar questions and
one run of a 3B model at temperature 0, so a single different answer moves a rate by 14 to 20
points. The paper index only covers the first three pages of each PDF, which leaves out the methods
and results sections. The first chunk of `2005.11401v1.pdf` is mostly a garbled author list, which
probably explains why no mode retrieved the original RAG paper. The paper graph was extracted from
only 40 of the 165 chunks. The metrics are string proxies: two answers that pass the keyword check
are wrong by my review (ARES dense, Route Blue graph), correct answers fail it (RAPTOR graph and
every refusal), and the citation metric fails on formatting alone. None of this makes one mode
better in general. On this corpus, hybrid retrieval was the most reliable default, and graph
traversal only helped when the question named an entity exactly the way the graph spells it.
