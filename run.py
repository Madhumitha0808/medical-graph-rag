import argparse
import re
from src.config import settings
from src.graph_store import Neo4jStore, LocalGraphStore
from src.graph_builder import build_graph
from src.retriever import retrieve
from src.qa import answer_question
from src.text_utils import query_terms, expanded_terms, detect_subject, subject_matches, detect_intent, INTENT_CUES, text_has_any


def get_store(use_simple: bool):
    if use_simple:
        return LocalGraphStore()
    return Neo4jStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)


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
    if intent in INTENT_CUES and text_has_any(t, INTENT_CUES[intent]):
        score += 2
    return score


def main():
    parser = argparse.ArgumentParser(description="Medical Graph RAG")
    parser.add_argument("-simple", action="store_true", help="Run local mode without Neo4j")
    parser.add_argument("-construct_graph", action="store_true", help="Build graph from documents")
    parser.add_argument("-inference", action="store_true", help="Run question answering")
    parser.add_argument("-data_path", type=str, default="./data/mimic_ex")
    parser.add_argument("-question", type=str, default="")
    parser.add_argument("-prompt_file", type=str, default="./prompt.txt")
    parser.add_argument("-top_k", type=int, default=3)
    args = parser.parse_args()

    store = get_store(args.simple)
    store.verify()

    try:
        should_build = args.construct_graph or args.simple
        if should_build:
            stats = build_graph(
                store,
                data_path=args.data_path,
                use_llm=settings.llm_enabled,
                api_key=settings.openai_api_key,
                model=settings.model,
                clear=True,
            )
            if not args.simple or args.construct_graph:
                print("Graph constructed:")
                print(stats)

        if args.inference or args.simple:
            question = args.question.strip()
            if not question:
                with open(args.prompt_file, "r", encoding="utf-8") as f:
                    question = f.read().strip()

            contexts = retrieve(store, question, top_k=args.top_k)
            # extra safety for subject-focused questions
            subject = detect_subject(question)
            if subject and contexts:
                ranked = sorted(contexts, key=lambda c: _context_score(question, c.get("text", "")), reverse=True)
                best = _context_score(question, ranked[0].get("text", ""))
                contexts = [c for c in ranked if _context_score(question, c.get("text", "")) >= best - 2][:args.top_k]

            result = answer_question(question, contexts)

            print("\n=== Answer ===")
            print(result["answer"])
            print("\n" + result["disclaimer"])
            if contexts:
                print("\nSources:")
                for c in contexts:
                    print(f"- {c['source']}")

        if not args.simple and not args.construct_graph and not args.inference:
            print("Use -simple, -construct_graph, or -inference.")
            print('Example: python run.py -simple -data_path ./data/mimic_ex -question "What is the main symptom of the patient?"')
            print("Example: python run.py -construct_graph -data_path ./data/mimic_ex")
            print('Example: python run.py -inference -question "What medication is the diabetes patient taking?"')
    finally:
        store.close()


if __name__ == "__main__":
    main()
