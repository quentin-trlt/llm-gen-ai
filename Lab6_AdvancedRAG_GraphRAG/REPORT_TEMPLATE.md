# Lab 6 report: Advanced RAG and GraphRAG

## Run configuration

- Provider:
- Generation model:
- Embedding model:
- Corpus files and chunk settings:
- Retrieval modes and top-k:
- Graph source (seed or extracted), extraction limit:
- Date / environment:

## Questions and experiment design

Describe the fixed questions, expected evidence labels, and which settings changed. Keep
corpus, provider, generation model, and evaluation questions fixed when comparing retrieval.

## Quantitative comparison

| Mode | Source-hit@k | MRR | Keyword pass rate | Valid citation rate | Mean latency |
|---|---:|---:|---:|---:|---:|
| Dense | | | | | |
| Hybrid | | | | | |
| Graph | | | | | |

Explain the denominator for each metric and any missing labels.

## Manual evidence audit

Inspect at least five answer/evidence pairs. For each, state whether each material claim is
supported by the cited passage(s), whether the citation is specific enough, and whether the
answer should have abstained.

| Question | Mode | Claim supported? | Evidence IDs | Failure or strength |
|---|---|---|---|---|
| | | | | |

## Graph quality

Report entity and relation coverage, extraction errors or name inconsistencies, provenance
coverage, and one useful or misleading path. Explain what the deterministic seed graph hides.

## Optional Ragas comparison

If run, record the evaluator model, faithfulness results, disagreements with manual review,
and any additional latency/cost. If not run, state why. Do not treat the judge score as truth.

## Findings and limitations

Describe one improvement, one regression, one unanswerable case, and the next change you
would test. Discuss corpus size, question-set size, graph extraction quality, model
variability, and why these results do not establish a universal winner.
