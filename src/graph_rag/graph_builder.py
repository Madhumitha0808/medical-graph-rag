import re
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer

GENERIC_TERMS = {
    "condition", "common", "symptoms", "include", "includes", "including",
    "may", "often", "people", "called", "such", "especially", "helps",
    "cause", "causes", "risk", "treatment", "care", "medical",
}


def _clean_term(term: str) -> str:
    term = term.lower().strip()
    term = re.sub(r"[^a-z0-9\s-]", "", term)
    term = re.sub(r"\s+", " ", term)
    return term.strip()


def build_graph(chunks: list[str], top_terms_per_chunk: int = 6) -> nx.Graph:
    """
    Build a lightweight knowledge graph:
    - chunk nodes hold the source text
    - term nodes represent important medical terms/phrases
    - edges: chunk -> term (mentions), term <-> term (co-occurs)
    """
    G = nx.Graph()
    if not chunks:
        return G

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    X = vectorizer.fit_transform(chunks)
    features = vectorizer.get_feature_names_out()

    for i, chunk in enumerate(chunks):
        chunk_id = f"chunk_{i}"
        G.add_node(chunk_id, kind="chunk", label=f"Chunk {i + 1}", text=chunk)

        row = X[i].toarray().ravel()
        top_idx = [idx for idx in row.argsort()[::-1] if row[idx] > 0][:top_terms_per_chunk]

        terms = []
        for idx in top_idx:
            term = _clean_term(features[idx])
            if len(term) < 3 or term.isdigit() or term in GENERIC_TERMS:
                continue
            if term not in terms:
                terms.append(term)

        for term in terms:
            term_id = f"term:{term}"
            if not G.has_node(term_id):
                G.add_node(term_id, kind="term", label=term)
            G.add_edge(chunk_id, term_id, relation="mentions")

        for a in range(len(terms)):
            for b in range(a + 1, len(terms)):
                ta, tb = f"term:{terms[a]}", f"term:{terms[b]}"
                if G.has_edge(ta, tb):
                    G[ta][tb]["weight"] = G[ta][tb].get("weight", 1) + 1
                else:
                    G.add_edge(ta, tb, relation="co_occurs", weight=1)

    return G
