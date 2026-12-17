from src.chunker import chunk_text
from src.graph_builder import rule_extract


def test_chunk_text_returns_chunks():
    chunks = chunk_text("Asthma causes wheezing and shortness of breath. It can worsen at night.", chunk_size=40, overlap=5)
    assert len(chunks) >= 2
    assert all(c for c in chunks)


def test_rule_extract_filters_junk():
    graph = rule_extract("Patient has asthma exacerbation with wheezing and shortness of breath. He was treated with a bronchodilator inhaler.")
    entities = " ".join(graph["entities"])
    assert "asthma" in entities
    assert "patient is" not in entities
    assert "was elevated" not in entities
