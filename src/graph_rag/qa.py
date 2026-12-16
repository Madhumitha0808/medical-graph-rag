import os

DISCLAIMER = "Demo only — not medical advice. Consult a qualified clinician for medical decisions."


def answer_question(query: str, contexts: list[dict]) -> dict:
    if not contexts:
        return {
            "answer": "I couldn't find relevant information in the loaded documents for that question.",
            "mode": "Extractive demo",
            "disclaimer": DISCLAIMER,
        }

    context_text = "\n\n".join([f"[Source: {c['source']}]\n{c['text']}" for c in contexts])
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"

    if api_key and api_key != "your_key_here":
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=model,
                temperature=0.2,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a medical information assistant. "
                            "Answer ONLY using the provided context. "
                            "If the context is insufficient, say so clearly. "
                            "Be factual, concise, and professional. Do not mention chunk IDs."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context_text}\n\nQuestion: {query}",
                    },
                ],
            )
            return {
                "answer": response.choices[0].message.content.strip(),
                "mode": f"LLM ({model})",
                "disclaimer": DISCLAIMER,
            }
        except Exception:
            # fall back to extractive mode if LLM call fails
            pass

    # Clean extractive answer: lead with the best-matching evidence.
    best = contexts[0]["text"]
    extra = [c["text"] for c in contexts[1:] if c["text"] not in best]
    answer = best if not extra else best + "\n\nAdditional relevant information:\n" + "\n\n".join(extra)
    return {
        "answer": answer,
        "mode": "Extractive demo (no API key configured)",
        "disclaimer": DISCLAIMER,
    }
