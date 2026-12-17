from src.chunker import chunk_text
from src.graph_builder import rule_extract

def test_chunk_text():
    chunks = chunk_text("Asthma causes wheezing and shortness of breath. It can worsen at night.", chunk_size=40, overlap=5)
    assert len(chunks) >= 2

def test_rule_extract():
    g = rule_extract("Patient has asthma exacerbation with wheezing and shortness of breath.")
    assert "asthma" in " ".join(g["entities"])
