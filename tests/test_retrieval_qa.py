from src.text_utils import query_terms, split_sentences
from src.qa import answer_question
from src.graph_store import LocalGraphStore
from src.graph_builder import build_graph
from src.retriever import retrieve


def _n(s: str) -> str:
    return " ".join((s or "").replace("\u202f", " ").replace("\xa0", " ").lower().split())


def test_query_terms_filters_stopwords():
    terms = query_terms("What is the main symptom of the patient?")
    assert "what" not in terms
    assert "the" not in terms
    assert "main" not in terms
    assert "symptom" in terms


def test_split_sentences():
    sents = split_sentences("He had wheezing. He had cough.")
    assert len(sents) == 2


REAL_CONTEXTS = [
    {
        "source": "patient_0.txt",
        "text": "Patient is a 67-year-old male with a history of hypertension and type 2 diabetes. He presented with chest tightness, shortness of breath, and wheezing for two days. Symptoms worsened at night and after exposure to cold air. Physical exam noted bilateral expiratory wheeze. Oxygen saturation was 93% on room air. He was treated with a bronchodilator inhaler and inhaled corticosteroid. Diagnosis: asthma exacerbation."
    },
    {
        "source": "patient_1.txt",
        "text": "Patient is a 54-year-old female with type 2 diabetes mellitus. She reports increased thirst, frequent urination, fatigue, and blurred vision. Blood glucose was elevated. HbA1c was above target. She was counseled on diet, exercise, and glucose monitoring. Metformin was continued."
    },
]


def test_asthma_symptoms_do_not_mix_diabetes():
    ans = answer_question("What symptoms did the asthma patient report?", REAL_CONTEXTS)
    text = _n(ans["answer"])
    assert "wheezing" in text or "shortness of breath" in text or "chest tightness" in text
    assert "frequent urination" not in text
    assert "blurred vision" not in text


def test_diabetes_medication_is_correct():
    ans = answer_question("What medication is the diabetes patient taking?", REAL_CONTEXTS)
    text = _n(ans["answer"])
    assert "metformin" in text


def test_age_question_is_focused():
    ans = answer_question("How old is the asthma patient?", REAL_CONTEXTS)
    text = _n(ans["answer"])
    assert "67" in text
    assert "metformin" not in text


def test_missing_info():
    ans = answer_question("What is the patient's blood type?", REAL_CONTEXTS)
    text = _n(ans["answer"])
    assert "do not contain" in text or "not recorded" in text or "not documented" in text


def test_yes_no_question():
    ans = answer_question("Does the diabetes patient have asthma?", REAL_CONTEXTS)
    text = _n(ans["answer"])
    assert "yes" in text
    assert "67" in text or "male" in text or "patient 0" in text or "patient_0" in text


def test_local_graph_retrieval_and_answer(tmp_path):
    store = LocalGraphStore()
    stats = build_graph(store, data_path="./data/mimic_ex", use_llm=False, clear=True)
    assert stats["documents"] >= 2
    assert stats["chunks"] >= 2
    assert stats["entities"] > 0

    contexts = retrieve(store, "What medication is the diabetes patient taking?", top_k=2)
    ans = answer_question("What medication is the diabetes patient taking?", contexts)
    assert "metformin" in _n(ans["answer"])
