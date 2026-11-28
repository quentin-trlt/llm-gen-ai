from pathlib import Path

from lab06.graph import build_from_seed, extract_triples, graph_retrieve
from lab06.rag_pipeline import run
from lab06.retrieve import reciprocal_rank_fusion, sparse_search

ROOT = Path(__file__).resolve().parents[1]


def corpus_chunks():
    return [{"chunk_id": f"{path.name}#text-0", "source": path.name, "page": None,
             "text": path.read_text(encoding="utf-8"), "vector": [1.0, 0.0]}
            for path in sorted((ROOT / "data" / "corpus").glob("*.md"))]


class FakeProvider:
    model = "fake"
    embedding_id = "fake"

    def __init__(self, reply="ok"):
        self.reply = reply

    def embed(self, texts, *, query=False):
        return [[1.0, 0.0] for _ in texts]

    def generate(self, system, prompt, temperature=0):
        return self.reply


def test_sparse_search_ranks_exact_terms_and_handles_empty_query():
    chunks = corpus_chunks()
    top = sparse_search("23:30 weekday evening", chunks, top_k=2)
    assert top[0]["source"] == "02-routes.md"
    assert top[0]["score"] > 0 and "score" not in chunks[0]
    assert sparse_search("!!!", chunks) == []
    assert sparse_search("cafeteria menu", chunks) == []


def test_rrf_uses_ranks_and_deduplicates():
    a, b, c = ({"chunk_id": name, "score": score} for name, score in (("a", 900), ("b", 0.1), ("c", 5)))
    fused = reciprocal_rank_fusion([[a, b], [b, c]], top_k=3, rrf_k=60)
    assert [row["chunk_id"] for row in fused] == ["b", "a", "c"]
    assert abs(fused[0]["fusion_score"] - (1 / 62 + 1 / 61)) < 1e-12
    assert all("score" not in row for row in fused)


def test_graph_retrieve_traverses_seed_graph_with_provenance():
    graph = build_from_seed(ROOT / "data" / "graph_seed.json")
    chunks = corpus_chunks()
    rows = graph_retrieve("Which organization operates route blue?", graph, chunks, top_k=4)
    assert rows[0]["source"] == "02-routes.md"
    assert all(edge["hop"] <= 2 for row in rows for edge in row["graph_edges"])
    assert all(row["chunk_id"] in edge["chunk_ids"] for row in rows for edge in row["graph_edges"])
    assert graph_retrieve("What is the cafeteria menu?", graph, chunks) == []
    one_hop = graph_retrieve("Route Blue", graph, chunks, max_hops=1)
    assert {row["source"] for row in one_hop} == {"02-routes.md"}


def test_extract_triples_strips_thinking_and_survives_bad_json():
    chunk = {"chunk_id": "x#text-0", "text": "MetroWorks operates Route Blue."}
    reply = '<think>{"no": 1}</think>{"triples": [{"subject": "MetroWorks", "relation": "operates", "object": "Route Blue"}]}'
    assert extract_triples(chunk, FakeProvider(reply)) == [
        {"subject": "MetroWorks", "relation": "operates", "object": "Route Blue", "chunk_id": "x#text-0"}]
    assert extract_triples(chunk, FakeProvider("not json")) == []


def test_run_returns_same_schema_for_every_mode():
    graph = build_from_seed(ROOT / "data" / "graph_seed.json")
    for mode in ("dense", "hybrid", "graph"):
        result = run("Who operates Route Blue?", corpus_chunks(), FakeProvider(), mode, graph, 2)
        assert set(result) == {"question", "mode", "answer", "sources", "seconds"}
        assert result["sources"] and all("vector" not in row for row in result["sources"])
