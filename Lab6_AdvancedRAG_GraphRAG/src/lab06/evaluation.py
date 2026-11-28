"""Small transparent metrics; treat them as diagnostic signals, not truth."""
import json
from pathlib import Path

from .rag_pipeline import run


def source_metrics(sources, expected_sources):
    if not expected_sources:
        return {"source_hit_at_k": None, "mrr": None}
    ranked = [row["source"] for row in sources]
    hit_rank = next((i + 1 for i, source in enumerate(ranked)
                     if source in expected_sources), None)
    return {"source_hit_at_k": hit_rank is not None,
            "mrr": 1 / hit_rank if hit_rank else 0.0}


def citation_presence(answer, sources):
    cited_ids = {row["chunk_id"] for row in sources}
    return any(f"[{chunk_id}]" in answer for chunk_id in cited_ids)


def evaluate_cases(cases, chunks, provider, mode, graph=None, top_k=4):
    rows = []
    for case in cases:
        result = run(case["question"], chunks, provider, mode=mode, graph=graph, top_k=top_k)
        metrics = source_metrics(result["sources"], case.get("expected_sources", []))
        expected_entities = case.get("graph_entities", [])
        if graph is not None and expected_entities:
            graph_nodes = {node.casefold() for node in graph.get("nodes", [])}
            metrics["graph_entity_coverage"] = (
                sum(entity.casefold() in graph_nodes for entity in expected_entities)
                / len(expected_entities)
            )
        else:
            metrics["graph_entity_coverage"] = None
        keywords = case.get("keywords", [])
        metrics["keyword_match"] = (
            all(word.casefold() in result["answer"].casefold() for word in keywords)
            if keywords else None
        )
        metrics["citation_present"] = citation_presence(result["answer"], result["sources"])
        rows.append({**result, **metrics})
    return rows


def load_cases(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Evaluation case file must be a nonempty JSON list")
    return data
