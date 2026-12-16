import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def retrieve(G: nx.Graph, query: str, chunks: list[dict], top_k: int = 3) -> list[dict]:
    """Retrieve relevant chunks using TF-IDF similarity + graph neighbor boost."""
    if not chunks or not query.strip():
        return []

    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(texts + [query])
    sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    ranked = sims.argsort()[::-1]

    best_idx = int(ranked[0])
    best_chunk_id = chunks[best_idx]["chunk_id"]
    related_terms = set()
    if G.has_node(best_chunk_id):
        related_terms = {
            n for n in G.neighbors(best_chunk_id)
            if G.nodes[n].get("kind") == "term"
        }

    scored = []
    for idx in ranked:
        base = float(sims[idx])
        if base <= 0:
            continue  # only return chunks that actually match the query

        chunk = chunks[int(idx)]
        cid = chunk["chunk_id"]
        boost = 0.0
        if G.has_node(cid):
            chunk_terms = {
                n for n in G.neighbors(cid)
                if G.nodes[n].get("kind") == "term"
            }
            boost = 0.02 * len(related_terms & chunk_terms)

        scored.append({
            "chunk_id": cid,
            "text": chunk["text"],
            "source": chunk.get("source", "unknown"),
            "score": round(base + boost, 4),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]
