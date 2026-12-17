from src.chunker import load_text_files, chunk_text
from src.qa import answer_question


def _n(s: str) -> str:
    return " ".join((s or "").replace("\u202f", " ").replace("\xa0", " ").lower().split())


def load_real_contexts():
    contexts = []
    for doc in load_text_files("./data/mimic_ex"):
        chunks = chunk_text(doc["text"]) or [doc["text"]]
        for i, ch in enumerate(chunks):
            contexts.append({"source": doc["source"], "chunk_id": f"{doc['source']}::{i}", "text": ch})
    return contexts


def test_diabetes_patient_asthma_yes():
    ans = _n(answer_question("Does the diabetes patient have asthma?", load_real_contexts())["answer"])
    assert "yes" in ans
    assert "67" in ans or "male" in ans or "patient 0" in ans or "patient_0" in ans


def test_insulin_not_recorded():
    ans = _n(answer_question("Was insulin prescribed?", load_real_contexts())["answer"])
    assert "no" in ans or "not recorded" in ans or "do not contain" in ans or "not documented" in ans


def test_female_patient_medication_metformin_only():
    ans = _n(answer_question("What medication was prescribed to the female patient?", load_real_contexts())["answer"])
    assert "metformin" in ans
    assert "bronchodilator" not in ans
    assert "inhaled corticosteroid" not in ans


def test_wheezing_and_diabetes_identifies_correct_patient():
    ans = _n(answer_question("Who is the patient that has wheezing and diabetes?", load_real_contexts())["answer"])
    assert "67" in ans or "male" in ans or "patient 0" in ans or "patient_0" in ans
    assert "54-year-old female" not in ans


def test_blood_pressure_not_recorded():
    ans = _n(answer_question("What is the patient's blood pressure?", load_real_contexts())["answer"])
    assert "do not contain" in ans or "not recorded" in ans
    assert "glucose" not in ans
