from src.config import settings

DISCLAIMER = "For educational demonstration only. Not medical advice."


def answer_question(query: str, contexts: list[dict]) -> dict:
    if not contexts:
        return {
            "answer": "No relevant information was found in the loaded documents for this question.",
            "disclaimer": DISCLAIMER,
        }

    context_text = "\n\n".join([f"[Source: {c['source']}]\n{c['text']}" for c in contexts])

    if settings.llm_enabled:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=settings.openai_api_key)
            resp = client.chat.completions.create(
                model=settings.model,
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a medical information assistant. Answer ONLY using the provided context. "
                            "If the context is insufficient, say so clearly. Be factual, concise, and professional. "
                            "Do not mention internal IDs or system implementation details."
                        ),
                    },
                    {"role": "user", "content": f"Context:\n{context_text}\n\nQuestion: {query}"},
                ],
            )
            answer = (resp.choices[0].message.content or "").strip()
            if answer:
                return {"answer": answer, "disclaimer": DISCLAIMER}
        except Exception:
            pass

    # Evidence-based extractive answer (default, no API key needed)
    best = contexts[0]["text"].strip()
    extras = []
    for c in contexts[1:]:
        t = c["text"].strip()
        if t and t not in best and t not in extras:
            extras.append(t)

    answer = best
    if extras:
        answer += "\n\n" + "\n\n".join(extras)

    return {"answer": answer, "disclaimer": DISCLAIMER}
