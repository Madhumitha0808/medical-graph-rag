import re
from collections import Counter

from src.chunker import load_text_files, chunk_text
from src.llm import chat, extract_json
from src.config import settings

STOP = {
    "the","and","for","with","that","this","are","was","were","can","may","include","includes","including",
    "such","often","also","called","people","when","than","into","have","has","had","from","them","their",
    "your","you","about","over","more","patient","reports","report","noted","after","before","days","history",
    "presented","treated","diagnosis","improved","elevated","target","scheduled","continued","counseled","room",
    "air","exam","physical","old","year","male","female","she","he","denies","complains"
}

KNOWN = [
    "asthma","asthma exacerbation","wheezing","shortness of breath","chest tightness","coughing",
    "hypertension","high blood pressure","type 2 diabetes","diabetes mellitus","blood glucose","blood sugar",
    "fatigue","blurred vision","frequent urination","increased thirst","metformin","insulin",
    "inhaled corticosteroid","bronchodilator inhaler","oxygen saturation","obesity","smoking",
    "cold air","allergens","respiratory infections","exercise"
]


def _clean_entity(e: str) -> str:
    e = " ".join((e or "").lower().split())
    e = re.sub(r"[^a-z0-9\s-]", "", e).strip()
    if not e or len(e) < 3:
        return ""
    if e in STOP or e.startswith("patient "):
        return ""
    if e in {"year-old", "type", "old", "male", "female"}:
        return ""
    if any(p in e for p in ["was elevated", "is a", "reports ", "presented with", "year old"]):
        return ""
    if len(e.split()) > 5:
        return ""
    return e


def rule_extract(text: str) -> dict:
    t = (text or "").lower()
    entities: list[str] = []

    for k in KNOWN:
        if k in t:
            ck = _clean_entity(k)
            if ck and ck not in entities:
                entities.append(ck)

    words = re.findall(r"\b[a-z][a-z-]{3,}\b", t)
    counts = Counter([w for w in words if w not in STOP])
    for w, _ in counts.most_common():
        if w in {"presented","history","treated","diagnosis","reports","improved","continued","counseled","scheduled","noted","elevated","patient"}:
            continue
        cw = _clean_entity(w)
        if cw and cw not in entities:
            entities.append(cw)
        if len(entities) >= 12:
            break

    relations = []
    rel_ents = entities[:8]
    for i in range(len(rel_ents)):
        for j in range(i + 1, min(len(rel_ents), i + 3)):
            relations.append({"source": rel_ents[i], "target": rel_ents[j], "relation": "RELATED_TO"})

    return {"entities": entities[:12], "relations": relations[:20]}


def llm_extract(text: str, api_key: str, model: str) -> dict:
    system = "You extract medical knowledge graph information. Return JSON only."
    user = f"""Extract medical entities and relations from the text.
Return JSON in this shape:
{{"entities":["..."],"relations":[{{"source":"...","relation":"...","target":"..."}}]}}

Text:
{text}"""
    try:
        out = chat(api_key, model, system, user, base_url=settings.openai_base_url)
        data = extract_json(out)
        if isinstance(data, dict) and isinstance(data.get("entities"), list):
            ents = []
            for e in data.get("entities", []):
                ce = _clean_entity(str(e))
                if ce and ce not in ents:
                    ents.append(ce)
            rels = []
            for r in data.get("relations", []):
                if not isinstance(r, dict):
                    continue
                s = _clean_entity(str(r.get("source", "")))
                t = _clean_entity(str(r.get("target", "")))
                rel = str(r.get("relation", "RELATED_TO")).upper().strip() or "RELATED_TO"
                if s and t and s != t:
                    rels.append({"source": s, "target": t, "relation": rel})
            if ents:
                return {"entities": ents[:12], "relations": rels[:20]}
    except Exception as e:
        print(f"[warn] LLM extraction failed, using rule-based fallback: {e}")
    return rule_extract(text)


def extract_graph(text: str, api_key: str = "", model: str = "gpt-4o-mini", use_llm: bool = False) -> dict:
    if use_llm and api_key:
        return llm_extract(text, api_key, model)
    return rule_extract(text)


def build_graph(store, data_path: str, use_llm: bool = False, api_key: str = "", model: str = "gpt-4o-mini", clear: bool = True) -> dict:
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

            graph = extract_graph(ch, api_key=api_key, model=model, use_llm=use_llm)
            entities = [e for e in graph.get("entities", []) if e]
            for e in entities:
                store.upsert_entity(e, "MedicalEntity")
                store.link_mention(chunk_id, e)

            for rel in graph.get("relations", []):
                s = rel.get("source")
                t = rel.get("target")
                r = rel.get("relation", "RELATED_TO")
                if s and t:
                    store.upsert_entity(s, "MedicalEntity")
                    store.upsert_entity(t, "MedicalEntity")
                    store.link_relation(s, t, r)

    stats = store.stats()
    stats["source_documents"] = len(docs)
    stats["processed_chunks"] = total_chunks
    return stats
