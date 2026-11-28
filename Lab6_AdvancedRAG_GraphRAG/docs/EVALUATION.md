# Evaluating the advanced RAG lab

## Technical-paper corpus and OCR

The paper manifest contains 24 arXiv research PDFs selected for retrieval, GraphRAG, evaluation,
and agent topics. The downloader saves source URLs and SHA-256 checksums in
data/pdfs/download_manifest.json. Keep the PDFs local; the source manifest and checksums are
sufficient for your report and reproducibility.

PyMuPDF extracts selectable text first. Pages with very little extracted text use
Page.get_textpage_ocr, which calls the system Tesseract engine. This fallback is intentionally
selective because OCR is much slower than normal text extraction. Record whether OCR was used,
inspect warnings, and manually compare OCR passages with source pages when results look odd.
Equations, columns, tables, and low-quality scans may be read incorrectly.

## Required local measures

- Source-hit@k: whether a labeled source appears in retrieved evidence.
- MRR: reciprocal rank of the first retrieved chunk with a matching gold source.
- Graph entity coverage: fraction of the case's labeled entities present in the graph. It
  measures node coverage, not relation correctness or traversal quality.
- Keyword pass rate: whether reference terms appear in the answer. This is a weak string
  proxy: synonyms and correct paraphrases can fail; unsupported answers can pass.
- Citation presence: whether the answer cites a retrieved evidence ID. It does not verify
  that the cited passage supports the claim.
- Latency: measured for the whole query call. One small run is not a benchmark.

Report the number of labeled examples and inspect the evidence, not just aggregate scores.
Use an unanswerable question to inspect abstention separately.

## Ragas, DeepEval, TruLens, and ARES

| Framework | What it can help examine | Lab use |
|---|---|---|
| Ragas | RAG metrics such as faithfulness, context precision/recall, and response relevance | Optional faithfulness score; keep judge model constant |
| DeepEval | LLM evaluation metrics and test-case regression checks | Extension: define a small repeated test set and compare runs |
| TruLens | Feedback functions and tracing around app executions | Extension: instrument the pipeline and inspect per-step traces |
| ARES | Automated RAG evaluation with judge models and trained lightweight judges in its research design | Read/compare design; this small corpus is not an ARES benchmark |

These frameworks operationalize different evaluation choices; their metrics are not
interchangeable ground truth. Judge models can be biased by wording, model family, and
reference quality. Include manual evidence review and disclose which model judged outputs.

## Optional Ragas runner

The lab's ragas_eval.py uses the Ragas metric-collection interface for faithfulness. Ragas
receives each question, retrieved contexts, and generated answer. The evaluator can be the
same Ollama or Vertex generation model, but should be held constant across comparisons. This
adds LLM calls. The runner does not create synthetic labels or claim the judge is independent.

References:

- [Ragas available metrics](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/)
- [Ragas faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)
- [Ragas model customization](https://docs.ragas.io/en/stable/howtos/customizations/customize_models/)
- [DeepEval documentation](https://docs.confident-ai.com/)
- [TruLens documentation](https://www.trulens.org/)
- [ARES paper](https://arxiv.org/abs/2311.09476)
