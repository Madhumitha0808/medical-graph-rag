from src.text_utils import detect_subject, subject_matches, query_terms, expanded_terms, detect_intent, INTENT_CUES, text_has_any


def _score(question: str, text: str) -> float:
    t = (text or "").lower()
    terms = query_terms(question)
    expanded = expanded_terms(question)
    intent = detect_intent(question)
    score = 0.0
    for term in terms:
        if term in t:
            score += 3
    for term in expanded:
        if term in t:
            score += 1
    subject = detect_subject(question)
    if subject:
        if subject_matches(subject, t):
            score += 2
        else:
            score -= 1
    if intent in INTENT_CUES and text_has_any(t, INTENT_CUES[intent]):
        score += 2
    return score


def retrieve(store, query: str, top_k: int = 3) -> list[dict]:
    results = store.search(query=query, limit=max(top_k, 10))
    if not results:
        return []

    # For small corpora, keep all matching records available to QA to avoid
    # dropping the right patient due to brittle ranking.
    if len(results) <= 10:
        ranked = sorted(results, key=lambda r: _score(query, r.get("text", "")), reverse=True)
        return ranked

    ranked = sorted(results, key=lambda r: _score(query, r.get("text", "")), reverse=True)
    return ranked[:top_k]
