import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "of", "to", "in", "on", "for", "with", "by",
    "at", "from", "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "this", "that",
    "these", "those", "he", "she", "they", "them", "his", "her", "their", "you", "your", "we", "our", "i",
    "me", "my", "do", "does", "did", "what", "which", "who", "whom", "when", "where", "why", "how", "can",
    "could", "should", "would", "may", "might", "will", "about", "into", "up", "down", "out", "over", "under",
    "again", "further", "than", "too", "very", "just", "now", "patient", "patients", "main", "tell", "me"
}

QUERY_EXPANSIONS = {
    "symptom": ["symptom", "symptoms", "presented", "reports", "complains", "wheezing", "shortness", "breath", "tightness", "coughing", "fatigue", "thirst", "urination", "blurred", "vision", "pain", "fever"],
    "symptoms": ["symptom", "symptoms", "presented", "reports", "complains", "wheezing", "shortness", "breath", "tightness", "coughing", "fatigue", "thirst", "urination", "blurred", "vision", "pain", "fever"],
    "medication": ["medication", "medications", "medicine", "treated", "treatment", "metformin", "insulin", "inhaler", "corticosteroid", "bronchodilator", "prescribed"],
    "medications": ["medication", "medications", "medicine", "treated", "treatment", "metformin", "insulin", "inhaler", "corticosteroid", "bronchodilator", "prescribed"],
    "medicine": ["medication", "medications", "medicine", "treated", "treatment", "metformin", "insulin", "inhaler", "corticosteroid", "bronchodilator", "prescribed"],
    "drug": ["medication", "medications", "medicine", "treated", "treatment", "metformin", "insulin", "inhaler", "corticosteroid", "bronchodilator", "prescribed"],
    "drugs": ["medication", "medications", "medicine", "treated", "treatment", "metformin", "insulin", "inhaler", "corticosteroid", "bronchodilator", "prescribed"],
    "treatment": ["treatment", "treated", "medication", "inhaler", "metformin", "insulin", "counseled", "bronchodilator", "corticosteroid"],
    "treated": ["treatment", "treated", "medication", "inhaler", "metformin", "insulin", "counseled", "bronchodilator", "corticosteroid"],
    "diagnosis": ["diagnosis", "diagnosed", "exacerbation", "diabetes", "asthma", "hypertension"],
}


def normalize(text: str) -> str:
    return " ".join((text or "").split())


def query_terms(query: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9-]+", (query or "").lower())
    terms = []
    for t in tokens:
        if len(t) < 3 or t in STOPWORDS:
            continue
        if t not in terms:
            terms.append(t)
    return terms


def expanded_query_terms(query: str) -> list[str]:
    base = query_terms(query)
    expanded = []
    for t in base:
        for item in QUERY_EXPANSIONS.get(t, [t]):
            if item not in expanded:
                expanded.append(item)
    # keep base terms first priority by also returning base; callers can use both
    return expanded or base


def split_sentences(text: str) -> list[str]:
    text = normalize(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    out = []
    for p in parts:
        p = p.strip()
        if p:
            out.append(p)
    return out if out else [text]
