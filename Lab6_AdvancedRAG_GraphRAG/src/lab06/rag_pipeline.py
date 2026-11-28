"""One result contract for dense, hybrid, and graph-assisted RAG."""
from time import perf_counter

from .generate import answer
from .graph import graph_retrieve
from .retrieve import dense_search, hybrid_search


def run(question, chunks, provider, mode="dense", graph=None, top_k=4):
    """Route to the selected retriever and return answer, evidence, and timing.

    Modes: dense, hybrid, graph. All modes must return the same schema:
    {question, mode, answer, sources, seconds}. The graph mode must use graph_retrieve.
    """
    if mode not in {"dense", "hybrid", "graph"}:
        raise ValueError("mode must be dense, hybrid, or graph")
    start = perf_counter()
    if mode == "dense":
        evidence = dense_search(question, chunks, provider, top_k)
    elif mode == "hybrid":
        evidence = hybrid_search(question, chunks, provider, top_k)
    else:
        if graph is None:
            raise ValueError("graph mode needs a loaded graph (run graph-build first)")
        evidence = graph_retrieve(question, graph, chunks, top_k)
    response = answer(question, evidence, provider)
    sources = [{key: value for key, value in row.items() if key != "vector"} for row in evidence]
    return {"question": question, "mode": mode, "answer": response,
            "sources": sources, "seconds": round(perf_counter() - start, 3)}
