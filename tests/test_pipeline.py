from src.ingest.loader import chunk_text
from src.graph_rag.graph_builder import build_graph
from src.graph_rag.retriever import retrieve


def test_chunk_text_returns_chunks():
    text = "Diabetes affects blood sugar. It can cause fatigue and thirst. Management includes diet and exercise."
    chunks = chunk_text(text, chunk_size=60, overlap=10)
    assert len(chunks) >= 2
    assert all(isinstance(c, str) and c for c in chunks)


def test_graph_build_and_retrieve():
    chunks = [
        "Diabetes mellitus causes high blood sugar. Symptoms include thirst, fatigue, and frequent urination.",
        "Hypertension is high blood pressure. It increases risk of stroke and heart attack.",
        "Asthma causes wheezing and shortness of breath. Triggers include allergens and smoke.",
    ]
    graph = build_graph(chunks)
    assert graph.number_of_nodes() > 0
    assert graph.number_of_edges() > 0

    results = retrieve(graph, "diabetes symptoms blood sugar", chunks, top_k=1)
    assert len(results) == 1
    assert "Diabetes" in results[0]["text"] or "blood sugar" in results[0]["text"].lower()
