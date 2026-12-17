import re

STOPWORDS = {
    "a","an","the","and","or","but","if","then","so","of","to","in","on","for","with","by","at","from","as",
    "is","are","was","were","be","been","being","it","its","this","that","these","those","he","she","they",
    "them","his","her","their","you","your","we","our","i","me","my","do","does","did","what","which","who",
    "whom","when","where","why","how","can","could","should","would","may","might","will","about","into","up",
    "down","out","over","under","again","further","than","too","very","just","now","patient","patients","main",
    "tell","me","have","has","had","any","there","take","taking"
}

INTENT_CUES = {
    "medication": [
        "metformin","insulin","inhaler","corticosteroid","bronchodilator","antibiotic",
        "treated with","treatment","medication","prescribed","continued","started on","taking"
    ],
    "symptom": [
        "presented with","reports","reported","complains","symptom","wheezing","shortness of breath",
        "chest tightness","cough","coughing","fatigue","blurred vision","frequent urination",
        "increased thirst","fever","pain","nausea"
    ],
    "age": [r"\b\d{1,3}\s*[- ]?year[- ]old\b", r"\bage\b"],
    "diagnosis": ["diagnosis","diagnosed with","history of","exacerbation"],
}


def normalize(text: str) -> str:
    return " ".join((text or "").split())


def split_sentences(text: str) -> list[str]:
    text = normalize(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    out = [p.strip() for p in parts if p.strip()]
    return out or [text]


def query_terms(query: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9-]+", (query or "").lower())
    terms = []
    for t in tokens:
        if len(t) < 3 or t in STOPWORDS:
            continue
        if t not in terms:
            terms.append(t)
    return terms


def detect_intent(query: str) -> str:
    q = (query or "").lower()
    terms = set(query_terms(query))
    if "blood type" in q:
        return "blood_type"
    if "old" in q or "age" in terms:
        return "age"
    if terms & {"medication","medications","medicine","medicines","drug","drugs","treated","treatment","prescribed"}:
        return "medication"
    if terms & {"symptom","symptoms","report","reports","reported","presented","complains","complained"}:
        return "symptom"
    if terms & {"diagnosis","diagnosed","condition"}:
        return "diagnosis"
    if is_yes_no_question(query):
        return "yes_no"
    return "general"


def detect_subject(query: str) -> str | None:
    q = (query or "").lower()
    if "diabetes" in q or "diabetic" in q:
        return "diabetes"
    if "asthma" in q or "asthmatic" in q:
        return "asthma"
    if "hypertension" in q or "high blood pressure" in q:
        return "hypertension"
    return None


def is_yes_no_question(query: str) -> bool:
    q = (query or "").strip().lower()
    return q.startswith(("does ","do ","is ","are ","was ","were ","has ","have ","can ","did "))


def expanded_terms(query: str) -> list[str]:
    terms = query_terms(query)
    expanded = list(terms)
    intent = detect_intent(query)
    extras = {
        "medication": ["medication","medicine","drug","treated","treatment","prescribed","continued","metformin","insulin","inhaler","bronchodilator","corticosteroid"],
        "symptom": ["symptom","presented","reports","complains","wheezing","shortness","breath","chest","tightness","coughing","fatigue","thirst","urination","blurred","vision","fever","pain"],
        "age": ["year-old","years","age"],
        "diagnosis": ["diagnosis","diagnosed","history","exacerbation"],
    }.get(intent, [])
    for t in extras:
        if t not in expanded:
            expanded.append(t)
    return expanded


def text_has_any(text: str, cues: list[str]) -> bool:
    t = (text or "").lower()
    for cue in cues:
        if cue.startswith("\\b") or "[" in cue or "(" in cue:
            if re.search(cue, t):
                return True
        elif cue.lower() in t:
            return True
    return False


def subject_matches(subject: str | None, text: str) -> bool:
    if not subject:
        return True
    t = (text or "").lower()
    if subject == "diabetes":
        return "diabetes" in t or "diabetic" in t
    if subject == "asthma":
        return "asthma" in t
    if subject == "hypertension":
        return "hypertension" in t or "high blood pressure" in t
    return subject in t
