"""Dense, sparse, and rank-fusion retrieval over the same source chunks."""
import math
import re
from collections import Counter

from . import config


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("Query and document embedding dimensions differ")
    return sum(float(x) * float(y) for x, y in zip(a, b))


def dense_search(query, chunks, provider, top_k=4):
    query_vector = provider.embed([query], query=True)[0]
    from .indexing import normalize
    query_vector = normalize(query_vector)
    rows = [{**row, "score": cosine(query_vector, row["vector"])} for row in chunks]
    return sorted(rows, key=lambda row: row["score"], reverse=True)[:top_k]


def sparse_search(query, chunks, top_k=4, k1=1.5, b=0.75):
    """Rank chunks with BM25-style scoring; return chunk dictionaries with score.

    Use tokens(), per-document term frequencies, document frequency, average document length,
    k1 and b. Empty query tokens should return an empty list. Do not modify source metadata.
    """
    query_terms = set(tokens(query))
    if not query_terms or not chunks:
        return []
    docs = [Counter(tokens(row["text"])) for row in chunks]
    lengths = [sum(doc.values()) for doc in docs]
    avg_length = sum(lengths) / len(docs) or 1.0
    n_docs = len(docs)
    idf = {}
    for term in query_terms:
        df = sum(term in doc for doc in docs)
        idf[term] = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
    rows = []
    for row, doc, length in zip(chunks, docs, lengths):
        norm = k1 * (1 - b + b * length / avg_length)
        score = sum(idf[term] * doc[term] * (k1 + 1) / (doc[term] + norm)
                    for term in query_terms if doc[term])
        if score > 0:
            rows.append({**row, "score": score})
    return sorted(rows, key=lambda row: row["score"], reverse=True)[:top_k]


def reciprocal_rank_fusion(rankings, top_k=4, rrf_k=None):
    """Combine ranked lists by reciprocal rank, deduplicating on chunk_id.

    Each input list is ordered best-first. For each row at zero-based position i, add
    1 / (rrf_k + i + 1). Return rows best-first with a fusion_score field. Do not average
    incomparable raw dense and BM25 scores.
    """
    rrf_k = config.RRF_K if rrf_k is None else rrf_k
    fused = {}
    for ranking in rankings:
        seen = set()
        for i, row in enumerate(ranking):
            chunk_id = row["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            entry = fused.setdefault(chunk_id, {
                **{key: value for key, value in row.items() if key != "score"},
                "fusion_score": 0.0,
            })
            entry["fusion_score"] += 1 / (rrf_k + i + 1)
    return sorted(fused.values(), key=lambda row: row["fusion_score"], reverse=True)[:top_k]


def hybrid_search(query, chunks, provider, top_k=4, candidate_k=12):
    dense = dense_search(query, chunks, provider, candidate_k)
    sparse = sparse_search(query, chunks, candidate_k)
    return reciprocal_rank_fusion([dense, sparse], top_k=top_k, rrf_k=config.RRF_K)
