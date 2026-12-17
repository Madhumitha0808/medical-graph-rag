from src.text_utils import query_terms, split_sentences
from src.qa import answer_question


def test_query_terms_filters_stopwords():
    terms = query_terms("What is the main symptom of the patient?")
    assert "what" not in terms
    assert "the" not in terms
    assert "main" not in terms
    assert "symptom" in terms


def test_split_sentences():
    sents = split_sentences("He had wheezing. He had cough.")
    assert len(sents) == 2
    assert sents[0] == "He had wheezing."


def test_answer_question_focuses_on_relevant_sentence():
    contexts = [
        {
            "source": "patient_0.txt",
            "text": "Patient has asthma exacerbation. He presented with chest tightness, shortness of breath, and wheezing for two days. He was treated with a bronchodilator inhaler."
        },
        {
            "source": "patient_1.txt",
            "text": "Patient has type 2 diabetes mellitus. She reports increased thirst, frequent urination, fatigue, and blurred vision. Metformin was continued."
        },
    ]
    ans = answer_question("What is the main symptom of the asthma patient?", contexts)
    text = ans["answer"].lower()
    assert "wheezing" in text or "shortness of breath" in text or "chest tightness" in text
    assert "increased thirst" not in text


def test_answer_question_medication():
    contexts = [
        {
            "source": "patient_0.txt",
            "text": "Patient has asthma exacerbation. He was treated with a bronchodilator inhaler and inhaled corticosteroid."
        },
        {
            "source": "patient_1.txt",
            "text": "Patient has type 2 diabetes mellitus. She was counseled on diet and exercise. Metformin was continued."
        },
    ]
    ans = answer_question("What medication is the diabetes patient taking?", contexts)
    text = ans["answer"].lower()
    assert "metformin" in text
    assert "bronchodilator" not in text
