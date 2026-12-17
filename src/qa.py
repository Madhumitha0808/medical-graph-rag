from src.llm import chat
from src.config import settings

DISCLAIMER = "For educational demonstration only. Not medical advice."

def answer_question(query: str, contexts: list[dict]) -> dict:
    if not contexts:
        return {"answer": "No relevant information was found in the loaded documents.", "disclaimer": DISCLAIMER}

    context_text = "\n\n".join([f"[Source: {c['source']}]\n{c['text']}" for c in contexts])

    if settings.llm_enabled:
        try:
            ans = chat(
                settings.openai_api_key,
                settings.model,
                "You are a medical information assistant. Answer ONLY from the provided context. Be factual and concise. Do not mention internal IDs.",
                f"Context:\n{context_text}\n\nQuestion: {query}",
                temperature=0.2,
            )
            if ans:
                return {"answer": ans, "disclaimer": DISCLAIMER}
        except Exception:
            pass

    # extractive fallback (works without API key)
    best = contexts[0]["text"].strip()
    extras = [c["text"].strip() for c in contexts[1:] if c["text"].strip() and c["text"].strip() not in best]
    answer = best if not extras else best + "\n\n" + "\n\n".join(extras)
    return {"answer": answer, "disclaimer": DISCLAIMER}
