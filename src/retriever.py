import re
from src.text_utils import detect_subject, subject_matches, query_terms, expanded_terms, detect_intent, INTENT_CUES, text_has_any


def _subject_focus_score(subject: str, text: str) -> int:
    t = (text or "").lower()
    if subject == "diabetes":
        mentions = len(re.findall(r"\bdiabet\w*\b", t))
        history = bool(re.search(r"(history of|past medical history|pmh)[^\n.]*\bdiabet\w*\b", t))
    elif subject == "asthma":
        mentions = len(re.findall(r"\basthma\b", t))
        history = bool(re.search(r"(history of|past medical history|pmh)[^\n.]*\basthma\b", t))
    elif subject == "hypertension":
        mentions = len(re.findall(r"\bhypertension\b|high blood pressure", t))
        history = bool(re.search(r"(history of|past medical history|pmh)[^\n.]*(hypertension|high blood pressure)", t))
    else:
        mentions = t.count(subject)
        history = False

    score = mentions * 3
    if history and mentions <= 1:
        score -= 4
    # diagnosis that points to a different condition
    m = re.search(r"diagnosis\s*:\s*([^\n.]+)", t)
    if m:
        diag = m.group(1).lower()
        if subject not in diag:
            score -= 4
        else:
            score += 4
    return score


def _context_score(question: str, text: str) -> float:
    t = (text or "").lower()
    terms = query_terms(question)
    expanded = expanded_terms(question)
    subject = detect_subject(question)
    intent = detect_intent(question)

    score = 0.0
    for term in terms:
        if term in t:
            score += 3
    for term in expanded:
        if term in t:
            score += 1

    if subject:
        score += _subject_focus_score(subject, t)
        if not subject_matches(subject, t):
            score -= 5

    if intent in INTENT_CUES and text_has_any(t, INTENT_CUES[intent]):
        score += 2

    return score


def retrieve(store, query: str, top_k: int = 3) -> list[dict]:
    results = store.search(query=query, limit=max(top_k, 8))
    if not results:
        return []

    subject = detect_subject(query)

    # Keep only subject-matching records when subject is explicit
    if subject:
        subject_filtered = [r for r in results if subject_matches(subject, r.get("text", ""))]
        if subject_filtered:
            results = subject_filtered

    # Re-rank by question relevance + subject focus
    ranked = []
    for i, r in enumerate(results):
        text = r.get("text", "") or ""
        score = _context_score(query, text)
        # small tie-breaker from graph/search score
        score += float(r.get("score", 0)) * 0.1
        score -= i * 0.05
        ranked.append((score, r))

    ranked.sort(key=lambda x: x[0], reverse=True)

    # If a subject is specified, keep only clearly relevant top records
    if subject and ranked:
        best = ranked[0][0]
        ranked = [(s, r) for s, r in ranked if s >= best - 3]

    return [r for _, r in ranked[:top_k]]
