import re
from collections import Counter
from src.chunker import load_text_files, chunk_text
from src.llm import chat, extract_json

STOP = {
    "the","and","for","with","that","this","are","was","were","can","may","include","includes","including",
    "such","often","also","called","people","when","than","into","have","has","had","from","they","them",
    "their","your","you","about","over","more","patient","reports","report","noted","after","before","days",
    "history","presented","treated","diagnosis","improved","elevated","target","scheduled","continued",
    "counseled","room","air","exam","physical","old","year","male","female"
}

KNOWN = [
    "asthma","asthma exacerbation","wheezing","shortness of breath","chest tightness","coughing",
    "hypertension","high blood pressure","type 2 diabetes","diabetes mellitus","blood glucose","blood sugar",
    "fatigue","blurred vision","frequent urination","increased thirst","metformin","insulin",
    "inhaled corticosteroid","bronchodilator inhaler","oxygen saturation","obesity","smoking",
    "heart disease","kidney disease","nerve damage","vision problems","heart attack","heart failure",
    "cold air","allergens","respiratory infections","exercise"
]


def rule_extract(text: str):
    t = text.lower()
    entities = []
    for k in KNOWN:
        if k in t and k not in entities:
            entities.append(k)

    # capture meaningful capitalized phrases
    for m in re.findall(r"\b([A-Z][a-zA-Z]+(?:\s+[a-zA-Z][a-zA-Z0-9-]+){0,3})\b", text):
        cand = " ".join(m.lower().split())
        if cand in STOP or len(cand) < 4:
            continue
        if cand in {"patient", "he", "she", "physical exam", "diagnosis"}:
            continue
        if (" " in cand or cand in {"metformin","insulin","wheezing","hypertension","diabetes","asthma","fatigue"}) and cand not in entities:
            entities.append(cand)

    words = re.findall(r"\b[a-z][a-z-]{3,}\b", t)
    counts = Counter([w for w in words if w not in STOP and len(w) > 3])
    for word, n in counts.most_common():
        if n < 1:
            continue
        if word in entities:
            continue
        # keep likely clinical single terms, skip generic ones
        if word in {"presented","history","treated","diagnosis","reports","improved","continued","counseled","scheduled","noted","elevated"}:
            continue
        entities.append(word)
        if len(entities) >= 12:
            break

    relations = []
    rel_ents = entities[:8]
    for i in range(len(rel_ents)):
        for j in range(i + 1, min(len(rel_ents), i + 4)):
            relations.append({"source": rel_ents[i], "target": rel_ents[j], "relation": "RELATED_TO"})
    return {"entities": entities[:12], "relations": relations[:20]}


def llm_extract(text: str, api_key: str, model: str):
    system = "You extract medical knowledge graph triples. Return JSON only."
    user = f"""Extract entities and relations from the medical text.
Return JSON with this shape:
{{"entities":["..."],"relations":[{{"source":"...","relation":"...","target":"..."}}]}}

Text:
{text}"""
    try:
        out = chat(api_key, model, system, user)
        data = extract_json(out)
        if isinstance(data, dict) and isinstance(data.get("entities"), list):
            rels = []
            for r in data.get("relations", []):
                if isinstance(r, dict) and r.get("source") and r.get("target"):
                    rels.append({
                        "source": str(r["source"]).lower().strip(),
                        "target": str(r["target"]).lower().strip(),
                        "relation": str(r.get("relation", "RELATED_TO")).upper().strip(),
                    })
            ents = [str(e).lower().strip() for e in data["entities"] if str(e).strip()]
            if ents:
                return {"entities": ents[:12], "relations": rels[:20]}
    except Exception:
        pass
    return rule_extract(text)


def extract_graph(text: str, api_key: str = "", model: str = "gpt-4o-mini", use_llm: bool = False):
    if use_llm and api_key:
        return llm_extract(text, api_key, model)
    return rule_extract(text)


def build_graph(store, data_path: str, use_llm: bool = False, api_key: str = "", model: str = "gpt-4o-mini", clear: bool = True):
    docs = load_text_files(data_path)
    if clear:
        store.clear()
    total_chunks = 0
    for doc in docs:
        store.upsert_document(doc["source"])
        chunks = chunk_text(doc["text"])
        for i, ch in enumerate(chunks):
            chunk_id = f"{doc['source']}::chunk_{i}"
            store.upsert_chunk(chunk_id, doc["source"], ch, i)
            total_chunks += 1
            g = extract_graph(ch, api_key=api_key, model=model, use_llm=use_llm)
            ents = [e for e in g.get("entities", []) if e]
            for e in ents:
                store.upsert_entity(e, "MedicalEntity")
                store.link_mention(chunk_id, e)
            for r in g.get("relations", []):
                s, t, rel = r.get("source"), r.get("target"), r.get("relation", "RELATED_TO")
                if s and t:
                    store.upsert_entity(s, "MedicalEntity")
                    store.upsert_entity(t, "MedicalEntity")
                    store.link_relation(s, t, rel)
    stats = store.stats()
    stats["source_documents"] = len(docs)
    stats["processed_chunks"] = total_chunks
    return stats
