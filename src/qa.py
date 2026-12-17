import re
from src.config import settings
from src.llm import chat
from src.text_utils import (
    INTENT_CUES,
    detect_intent,
    detect_subject,
    expanded_terms,
    is_yes_no_question,
    query_terms,
    split_sentences,
    subject_matches,
    text_has_any,
)

DISCLAIMER = "For educational demonstration only. Not medical advice."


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


def _filter_contexts(question: str, contexts: list[dict]) -> list[dict]:
    if not contexts:
        return []
    subject = detect_subject(question)
    scored = []
    for i, c in enumerate(contexts):
        text = c.get("text", "") or ""
        if subject and not subject_matches(subject, text):
            continue
        scored.append((_context_score(question, text), i, c))

    if not scored:
        # fallback to subject-matched only
        if subject:
            sm = [c for c in contexts if subject_matches(subject, c.get("text", ""))]
            if sm:
                contexts = sm
        return contexts[:1] if contexts else []

    scored.sort(key=lambda x: (-x[0], x[1]))
    best = scored[0][0]
    kept = [c for s, _, c in scored if s >= best - 2]
    return kept[:2] if kept else [scored[0][2]]


def _select_sentences(question: str, contexts: list[dict], max_sentences: int = 2) -> list[str]:
    terms = query_terms(question)
    expanded = expanded_terms(question)
    intent = detect_intent(question)
    subject = detect_subject(question)

    candidates = []
    seen = set()
    for ctx_idx, c in enumerate(contexts):
        text = c.get("text", "") or ""
        ctx_score = _context_score(question, text)
        for sent in split_sentences(text):
            key = sent.lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            s = sent.lower()

            base_overlap = sum(1 for t in terms if t in s)
            expanded_overlap = sum(1 for t in expanded if t in s)
            score = (base_overlap * 4) + (expanded_overlap * 1.2)

            if subject and subject in s:
                score += 2

            if intent in INTENT_CUES:
                if text_has_any(s, INTENT_CUES[intent]):
                    score += 6
                elif intent in {"medication", "symptom", "age", "blood_type", "diagnosis"}:
                    score -= 2

            if intent == "age" and re.search(r"\b\d{1,3}\s*[- ]?year[- ]old\b", s):
                score += 10

            if intent == "blood_type":
                if re.search(r"\b(a|b|ab|o)[+-]\b", s) or "blood type" in s:
                    score += 10
                else:
                    score -= 3

            # prefer sentences from the most relevant context
            score += ctx_score * 0.3
            score -= ctx_idx * 0.2

            threshold = 3.5 if intent in {"medication", "symptom", "age", "blood_type", "diagnosis"} else 1.5
            if score >= threshold:
                candidates.append((score, ctx_idx, sent))

    candidates.sort(key=lambda x: (-x[0], x[1]))
    if not candidates:
        return []

    selected = []
    for score, _, sent in candidates:
        if not selected or (len(selected) < max_sentences and score >= candidates[0][0] - 2.5):
            selected.append(sent)
        if len(selected) >= max_sentences:
            break
    return selected


def _yes_no_answer(question: str, contexts: list[dict]) -> str | None:
    if not is_yes_no_question(question):
        return None
    q = (question or "").lower()
    subject = detect_subject(question)

    asked = None
    for cond in ["asthma", "diabetes", "hypertension"]:
        if cond in q and cond != subject:
            asked = cond
            break
    if not asked:
        return None

    relevant = _filter_contexts(question, contexts)
    combined = " ".join((c.get("text", "") or "").lower() for c in relevant)
    has_asked = asked in combined or (asked == "diabetes" and "diabetic" in combined)

    subject_label = {
        "diabetes": "the diabetes patient",
        "asthma": "the asthma patient",
        "hypertension": "the hypertension patient",
    }.get(subject or "", "the patient")

    if has_asked:
        return f"Yes. Based on the available documents, {subject_label} has {asked} documented."
    return f"No. Based on the available documents, {subject_label} does not have {asked} documented."


def answer_question(question: str, contexts: list[dict]) -> dict:
    if not contexts:
        return {"answer": "No relevant information was found in the loaded documents.", "disclaimer": DISCLAIMER}

    contexts = _filter_contexts(question, contexts)
    intent = detect_intent(question)

    if intent == "blood_type":
        combined = " ".join((c.get("text", "") or "").lower() for c in contexts)
        if not re.search(r"\b(a|b|ab|o)[+-]\b", combined) and "blood type" not in combined:
            return {"answer": "The documents do not contain that information.", "disclaimer": DISCLAIMER}

    yn = _yes_no_answer(question, contexts)
    if yn:
        return {"answer": yn, "disclaimer": DISCLAIMER}

    context_text = "\n\n".join([f"[Source: {c['source']}]\n{c['text']}" for c in contexts])

    if settings.llm_enabled:
        try:
            ans = chat(
                settings.openai_api_key,
                settings.model,
                "You are a medical information assistant. Answer ONLY from the provided context. "
                "Answer the specific question asked. If the answer is not in the context, say the documents do not contain that information. "
                "Be factual and concise. Do not mention internal IDs or system details.",
                f"Context:\n{context_text}\n\nQuestion: {question}",
                temperature=0.0,
            )
            if ans:
                return {"answer": ans, "disclaimer": DISCLAIMER}
        except Exception as e:
            print(f"[warn] LLM answer failed, using document-based fallback: {e}")

    selected = _select_sentences(question, contexts)

    if not selected:
        if intent in {"medication", "symptom", "age", "blood_type", "diagnosis"}:
            return {"answer": "The documents do not contain enough information to answer that question.", "disclaimer": DISCLAIMER}
        for c in contexts:
            sents = split_sentences(c.get("text", ""))
            if sents:
                selected = [sents[0]]
                break

    answer = " ".join(selected).strip() or "The documents do not contain enough information to answer that question."
    return {"answer": answer, "disclaimer": DISCLAIMER}
