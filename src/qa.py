from src.config import settings
from src.llm import chat
from src.text_utils import query_terms, expanded_query_terms, split_sentences

DISCLAIMER = "For educational demonstration only. Not medical advice."


def _relevant_sentences(question: str, contexts: list[dict], max_sentences: int = 3) -> list[str]:
    terms = expanded_query_terms(question)
    base = query_terms(question)

    # Score each context: base-term matches matter most.
    ctx_base = []
    ctx_term = []
    for c in contexts:
        text_l = (c.get("text", "") or "").lower()
        ctx_base.append(sum(1 for t in base if t in text_l))
        ctx_term.append(sum(1 for t in terms if t in text_l))

    has_base_match = any(b > 0 for b in ctx_base)
    best_base = max(ctx_base) if ctx_base else 0

    scored = []
    seen = set()
    for idx, c in enumerate(contexts):
        text_l = (c.get("text", "") or "").lower()
        bctx = ctx_base[idx]
        tctx = ctx_term[idx]

        # If question has a base term that matches some context, skip unrelated contexts.
        if has_base_match and bctx == 0:
            continue

        for sent in split_sentences(c.get("text", "")):
            key = sent.lower().strip()
            if not key or key in seen:
                continue
            seen.add(key)
            s_l = sent.lower()
            overlap = sum(1 for t in terms if t in s_l)
            base_overlap = sum(1 for t in base if t in s_l)

            if overlap == 0 and base_overlap == 0:
                continue

            score = (base_overlap * 4) + (overlap * 2)
            # prefer sentences from the most question-relevant context
            score += bctx * 2
            score += min(tctx, 4) * 0.2
            # small penalty for lower-ranked chunks
            score -= idx * 0.3

            # if some context strongly matches base terms, avoid weak off-target sentences
            if has_base_match and best_base > 0 and bctx < best_base and base_overlap == 0:
                continue

            scored.append((score, idx, sent))

    scored.sort(key=lambda x: (-x[0], x[1]))
    top = scored[:max_sentences]
    # keep selected sentences in source order for readability
    top.sort(key=lambda x: x[1])
    return [s for _, _, s in top]


def answer_question(question: str, contexts: list[dict]) -> dict:
    if not contexts:
        return {"answer": "No relevant information was found in the loaded documents.", "disclaimer": DISCLAIMER}

    context_text = "\n\n".join([f"[Source: {c['source']}]\n{c['text']}" for c in contexts])

    if settings.llm_enabled:
        try:
            ans = chat(
                settings.openai_api_key,
                settings.model,
                "You are a medical information assistant. Answer ONLY from the provided context. "
                "Answer the specific question asked. Be factual and concise. Do not mention internal IDs.",
                f"Context:\n{context_text}\n\nQuestion: {question}",
                temperature=0.2,
            )
            if ans:
                return {"answer": ans, "disclaimer": DISCLAIMER}
        except Exception:
            pass

    selected = _relevant_sentences(question, contexts)

    # Fallback: pick the first relevant sentence from the best context only.
    if not selected:
        terms = set(expanded_query_terms(question))
        for c in contexts:
            for sent in split_sentences(c.get("text", "")):
                s_l = sent.lower()
                if any(t in s_l for t in terms):
                    selected = [sent]
                    break
            if selected:
                break

    if not selected and contexts:
        selected = split_sentences(contexts[0].get("text", ""))[:1]

    answer = " ".join(selected).strip()
    return {"answer": answer, "disclaimer": DISCLAIMER}
