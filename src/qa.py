import re
from src.config import settings
from src.llm import chat
from src.text_utils import split_sentences

DISCLAIMER = "For educational demonstration only. Not medical advice."


def _norm(text: str) -> str:
    return " ".join((text or "").split())


def _clean_text(text: str) -> str:
    text = (text or "").replace("\u202f", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return text.strip()


def _doc_name(source: str) -> str:
    name = (source or "document").split("/")[-1].replace(".txt", "").replace("_", " ").strip()
    return name.title() or "Document"


def _sentences(text: str) -> list[str]:
    return split_sentences(text)


def _has(text: str, *patterns: str) -> bool:
    t = (text or "").lower()
    for p in patterns:
        if re.search(p, t, flags=re.I):
            return True
    return False


def _mentions_diabetes(text: str) -> bool:
    return _has(text, r"\bdiabet(es|ic)\b", r"\btype\s*2\s*diabetes\b")


def _mentions_asthma(text: str) -> bool:
    return _has(text, r"\basthma\b")


def _has_asthma_symptoms(text: str) -> bool:
    return _has(text, r"\bwheez", r"\bshortness of breath\b", r"\bchest tightness\b", r"\basthma exacerbation\b")


def _mentions_hypertension(text: str) -> bool:
    return _has(text, r"\bhypertension\b", r"\bhigh blood pressure\b")


def _is_female(text: str) -> bool:
    return _has(text, r"\bfemale\b", r"\bwoman\b", r"\bshe\b", r"\bher\b")


def _is_male(text: str) -> bool:
    return _has(text, r"\bmale\b", r"\bman\b", r"\bhe\b", r"\bhis\b") and not _has(text, r"\bfemale\b")


def _extract_age(text: str) -> str | None:
    m = re.search(r"\b(\d{1,3})\s*[- ]?year[- ]old\b", text or "", flags=re.I)
    return m.group(1) if m else None


def _medication_sentences(text: str) -> list[str]:
    meds = []
    for s in _sentences(text):
        sl = s.lower()
        if _has(sl, r"\bmetformin\b", r"\binsulin\b", r"\binhaler\b", r"\bbronchodilator\b", r"\bcorticosteroid\b", r"\bantibiotic\b", r"\btreated with\b", r"\bmedication\b", r"\bprescribed\b", r"\bcontinued\b", r"\bstarted on\b"):
            meds.append(s)
    return meds


def _symptom_sentences(text: str) -> list[str]:
    out = []
    for s in _sentences(text):
        sl = s.lower()
        if _has(sl, r"\bpresented with\b", r"\breports\b", r"\bcomplain", r"\bsymptom", r"\bwheez", r"\bshortness of breath\b", r"\bchest tightness\b", r"\bcough", r"\bfatigue\b", r"\bblurred vision\b", r"\bfrequent urination\b", r"\bincreased thirst\b", r"\bfever\b", r"\bpain\b"):
            out.append(s)
    return out


def _record_label(ctx: dict) -> str:
    text = ctx.get("text", "") or ""
    age = _extract_age(text)
    sex = "female" if _is_female(text) else ("male" if _is_male(text) else None)
    parts = []
    if age:
        parts.append(f"{age}-year-old")
    if sex:
        parts.append(sex)
    if parts:
        return " ".join(parts) + f" ({_doc_name(ctx.get('source',''))})"
    return _doc_name(ctx.get("source", ""))


def _unique_contexts(contexts: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for c in contexts or []:
        key = ((c.get("source") or "").strip(), _norm(c.get("text") or ""))
        if not key[1] or key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def _all_contexts_text(contexts: list[dict]) -> str:
    parts = []
    for c in contexts:
        parts.append(f"Source: {_doc_name(c.get('source',''))}\n{_norm(c.get('text',''))}")
    return "\n\n".join(parts)


def _sex_query(ql: str) -> str | None:
    if re.search(r"\b(female|woman)\b", ql):
        return "female"
    if re.search(r"\b(male|man)\b", ql):
        return "male"
    return None


def _matches_subject_filters(text: str, ql: str) -> bool:
    sex = _sex_query(ql)
    if sex == "female" and not _is_female(text):
        return False
    if sex == "male" and not _is_male(text):
        return False
    if "diabetes patient" in ql or "diabetic patient" in ql:
        if not _mentions_diabetes(text):
            return False
    if "asthma patient" in ql:
        if not (_mentions_asthma(text) or _has_asthma_symptoms(text)):
            return False
    return True


def _answer_with_llm(question: str, contexts: list[dict]) -> str | None:
    if not settings.llm_enabled:
        return None
    context_text = _all_contexts_text(contexts)
    prompt = f"""Use only the patient records below.

Patient records:
{context_text}

Question: {question}

Instructions:
- Answer the specific question asked.
- Check every patient record before deciding.
- A patient may have multiple conditions (for example, diabetes and asthma can both be present in the same record).
- "Diabetes patient" means any patient record that mentions diabetes.
- "Asthma patient" means any patient record that mentions asthma or asthma symptoms/exacerbation.
- If the question asks whether a diabetes patient has asthma, answer Yes if any record shows diabetes and also shows asthma or asthma symptoms/exacerbation.
- When identifying a patient, include identifying details from the record when available (age, sex, and source name like Patient 0).
- If the question asks about a specific drug, test, measurement, or condition, mention it only if it is explicitly present.
- If the information is not recorded, say exactly: "The documents do not contain that information."
- If multiple patients match, list each matching patient clearly.
- Be factual and concise.
"""
    try:
        ans = chat(
            settings.openai_api_key,
            settings.model,
            "You are a careful medical record assistant. Use only the provided records. Do not guess.",
            prompt,
            temperature=0.0,
            base_url=settings.openai_base_url,
        ).strip() or None
        return _clean_text(ans) if ans else None
    except Exception as e:
        print(f"[warn] LLM answer failed, using rule-based fallback: {e}")
        return None


def _fallback_answer(question: str, contexts: list[dict]) -> str:
    q = (question or "").strip()
    ql = q.lower()
    contexts = _unique_contexts(contexts)
    if not contexts:
        return "No relevant information was found in the loaded documents."

    if "blood pressure" in ql or re.search(r"\bbp\b", ql):
        for c in contexts:
            for s in _sentences(c.get("text", "")):
                if re.search(r"\b(blood pressure|bp)\b[^\n.]{0,40}\d{2,3}\s*/\s*\d{2,3}", s.lower()) or re.search(r"\b\d{2,3}\s*/\s*\d{2,3}\s*mm\s*hg\b", s.lower()):
                    return s
        return "The documents do not contain a blood pressure reading."

    if "blood type" in ql:
        for c in contexts:
            t = c.get("text", "")
            if re.search(r"\b(a|b|ab|o)[+-]\b", t.lower()) or "blood type" in t.lower():
                for s in _sentences(t):
                    if re.search(r"\b(a|b|ab|o)[+-]\b", s.lower()) or "blood type" in s.lower():
                        return s
        return "The documents do not contain that information."

    if re.match(r"^(does|do|is|are|was|were|has|have|can|did)\b", ql):
        asked_insulin = "insulin" in ql
        asked_asthma = "asthma" in ql
        asked_diabetes = "diabetes" in ql or "diabetic" in ql
        asked_hypertension = "hypertension" in ql or "high blood pressure" in ql

        candidates = []
        if "diabetes patient" in ql or "diabetic patient" in ql:
            candidates = [c for c in contexts if _mentions_diabetes(c.get("text", ""))]
        elif "asthma patient" in ql:
            candidates = [c for c in contexts if _mentions_asthma(c.get("text", "")) or _has_asthma_symptoms(c.get("text", ""))]
        else:
            sex = _sex_query(ql)
            if sex == "female":
                candidates = [c for c in contexts if _is_female(c.get("text", ""))]
            elif sex == "male":
                candidates = [c for c in contexts if _is_male(c.get("text", ""))]
            else:
                candidates = list(contexts)
        if not candidates:
            candidates = list(contexts)

        positive = []
        for c in candidates:
            t = c.get("text", "")
            if asked_insulin:
                if _has(t, r"\binsulin\b"):
                    positive.append(c)
                continue
            if (("diabetes patient" in ql or "diabetic patient" in ql) and asked_asthma):
                if _mentions_asthma(t) or _has_asthma_symptoms(t):
                    positive.append(c)
                continue
            if ("asthma patient" in ql and asked_diabetes):
                if _mentions_diabetes(t):
                    positive.append(c)
                continue
            if asked_asthma:
                if _mentions_asthma(t) or _has_asthma_symptoms(t):
                    positive.append(c)
                continue
            if asked_diabetes:
                if _mentions_diabetes(t):
                    positive.append(c)
                continue
            if asked_hypertension:
                if _mentions_hypertension(t):
                    positive.append(c)
                continue
            terms = [w for w in re.findall(r"[a-zA-Z]{3,}", ql) if w not in {"does","did","have","has","patient","with","the","and","was","were","is","are","any"}]
            if any(w in t.lower() for w in terms):
                positive.append(c)

        if asked_insulin:
            if positive:
                return "Yes. " + " ".join(_medication_sentences(positive[0].get("text", ""))[:1])
            return "No. The documents do not record insulin being prescribed."

        if positive:
            names = "; ".join(_record_label(c) for c in positive)
            return f"Yes. Matching record(s): {names}."
        return "No. Based on the available documents, this is not documented for the matching patient record(s)."

    if ql.startswith("who "):
        wants_wheezing = "wheez" in ql
        wants_diabetes = "diabetes" in ql or "diabetic" in ql
        wants_asthma = "asthma" in ql
        wants_hypertension = "hypertension" in ql or "high blood pressure" in ql
        matches = []
        for c in contexts:
            t = c.get("text", "")
            ok = True
            if wants_wheezing:
                ok = ok and _has(t, r"\bwheez")
            if wants_diabetes:
                ok = ok and _mentions_diabetes(t)
            if wants_asthma:
                ok = ok and (_mentions_asthma(t) or _has_asthma_symptoms(t))
            if wants_hypertension:
                ok = ok and _mentions_hypertension(t)
            if ok:
                matches.append(c)
        if matches:
            lines = []
            for c in matches:
                evidence = []
                for s in _sentences(c.get("text", "")):
                    sl = s.lower()
                    if (wants_wheezing and "wheez" in sl) or (wants_diabetes and _mentions_diabetes(sl)) or (wants_asthma and (_mentions_asthma(sl) or _has_asthma_symptoms(sl))):
                        evidence.append(s)
                seen = set()
                ev = []
                for e in evidence:
                    k = e.lower()
                    if k not in seen:
                        seen.add(k)
                        ev.append(e)
                detail = f" Evidence: {' '.join(ev[:2])}" if ev else ""
                lines.append(f"- {_record_label(c)}.{detail}")
            return "Matching patient(s):\n" + "\n".join(lines)
        return "The documents do not contain enough information to identify a matching patient."

    if _has(ql, r"\bmedication\b", r"\bmedicine\b", r"\bdrug\b", r"\bprescribed\b", r"\btreatment\b", r"\btaking\b"):
        candidates = [c for c in contexts if _matches_subject_filters(c.get("text", ""), ql)]
        has_subject = bool(_sex_query(ql) or "diabetes patient" in ql or "diabetic patient" in ql or "asthma patient" in ql)
        if not candidates:
            candidates = [] if has_subject else list(contexts)
        if has_subject and not candidates:
            return "The documents do not contain medication information for the requested patient."

        if "diabetes" in ql or "diabetic" in ql:
            scored = []
            for c in candidates:
                t = c.get("text", "")
                score = 0
                if _mentions_diabetes(t):
                    score += 2
                if re.search(r"type\s*2\s*diabetes mellitus", t.lower()) or re.search(r"diagnosis\s*:[^\n.]*diabet", t.lower()):
                    score += 3
                if re.search(r"history of[^\n.]*diabet", t.lower()) and re.search(r"diagnosis\s*:[^\n.]*asthma", t.lower()):
                    score -= 2
                meds = _medication_sentences(t)
                if any(_has(s, r"\bmetformin\b", r"\binsulin\b") for s in meds):
                    score += 4
                scored.append((score, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            if scored:
                best = scored[0][0]
                candidates = [c for s, c in scored if s >= best - 1] or [scored[0][1]]

        lines = []
        for c in candidates:
            meds = _medication_sentences(c.get("text", ""))
            if not meds:
                continue
            if "diabetes" in ql or "diabetic" in ql:
                diabetes_meds = [s for s in meds if _has(s, r"\bmetformin\b", r"\binsulin\b", r"\bglucose monitoring\b", r"\bdiet\b", r"\bexercise\b")]
                if diabetes_meds:
                    meds = diabetes_meds
            sex = _sex_query(ql)
            if sex and _mentions_diabetes(c.get("text", "")):
                non_asthma = [s for s in meds if not (_has(s, r"\bbronchodilator\b", r"\binhaler\b", r"\bcorticosteroid\b") and not _has(s, r"\bmetformin\b", r"\binsulin\b"))]
                if non_asthma:
                    meds = non_asthma
            lines.append(f"- {_record_label(c)}: " + " ".join(meds[:2]))

        if lines:
            return "Medication information from the records:\n" + "\n".join(lines)
        return "The documents do not contain medication information for the requested patient."

    if "old" in ql or "age" in ql:
        for c in contexts:
            t = c.get("text", "")
            if not _matches_subject_filters(t, ql):
                continue
            age = _extract_age(t)
            if age:
                return f"The {_record_label(c)} is {age} years old."
        return "The documents do not contain that information."

    if _has(ql, r"\bsymptom\b", r"\bsymptoms\b"):
        lines = []
        for c in contexts:
            t = c.get("text", "")
            if not _matches_subject_filters(t, ql):
                continue
            syms = _symptom_sentences(t)
            if syms:
                if "asthma" in ql:
                    asthma_syms = [s for s in syms if _has(s, r"\bwheez", r"\bshortness of breath\b", r"\bchest tightness\b", r"\bcough", r"\basthma\b", r"\bexposure to cold air\b")]
                    if asthma_syms:
                        syms = asthma_syms
                lines.append(f"- {_record_label(c)}: " + " ".join(syms[:2]))
        if lines:
            return "Reported symptoms:\n" + "\n".join(lines)
        return "The documents do not contain symptom information for the requested patient."

    for c in contexts:
        sents = _sentences(c.get("text", ""))
        if sents:
            return sents[0]
    return "The documents do not contain enough information to answer that question."


def answer_question(question: str, contexts: list[dict]) -> dict:
    contexts = _unique_contexts(contexts)
    if not contexts:
        return {"answer": "No relevant information was found in the loaded documents.", "disclaimer": DISCLAIMER}

    llm_answer = _answer_with_llm(question, contexts)
    if llm_answer:
        llm_answer = _clean_text(llm_answer)
        # Guardrail: for yes/no questions, don't let the LLM miss an explicit match.
        if re.match(r"^(does|do|is|are|was|were|has|have|can|did)\b", (question or "").strip().lower()):
            llm_low = llm_answer.lower()
            if "do not contain" in llm_low or "not recorded" in llm_low or "not documented" in llm_low or "cannot determine" in llm_low:
                rb = _fallback_answer(question, contexts)
                if rb.lower().startswith("yes"):
                    return {"answer": _clean_text(rb), "disclaimer": DISCLAIMER}
        return {"answer": llm_answer, "disclaimer": DISCLAIMER}

    answer = _fallback_answer(question, contexts)
    return {"answer": _clean_text(answer), "disclaimer": DISCLAIMER}
