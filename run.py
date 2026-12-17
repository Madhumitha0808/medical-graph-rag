import argparse
from src.config import settings
from src.neo4j_store import Neo4jStore
from src.graph_builder import build_graph
from src.retriever import retrieve
from src.qa import answer_question
from src.chunker import load_text_files
from src.text_utils import query_terms, expanded_query_terms

parser = argparse.ArgumentParser()
parser.add_argument("-simple", action="store_true", help="Run simple local mode (no Neo4j)")
parser.add_argument("-construct_graph", action="store_true")
parser.add_argument("-inference", action="store_true")
parser.add_argument("-data_path", type=str, default="./data/mimic_ex")
parser.add_argument("-question", type=str, default="")
parser.add_argument("-prompt_file", type=str, default="./prompt.txt")
parser.add_argument("-top_k", type=int, default=3)
args = parser.parse_args()


def simple_mode():
    docs = load_text_files(args.data_path)
    chunks = []
    for d in docs:
        text = " ".join(d["text"].split())
        chunks.append({"source": d["source"], "text": text})

    question = args.question.strip() or open(args.prompt_file, encoding="utf-8").read().strip()
    terms = expanded_query_terms(question)
    base = set(query_terms(question))

    scored = []
    for c in chunks:
        text_l = c["text"].lower()
        score = 0
        for t in terms:
            if t in text_l:
                score += 2
        for t in base:
            if t in text_l:
                score += 1
        if score > 0:
            scored.append((score, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    contexts = [
        {"chunk_id": f"{c['source']}::0", "source": c["source"], "text": c["text"], "score": s}
        for s, c in scored[:args.top_k]
    ]

    result = answer_question(question, contexts)
    print("\n=== Answer ===")
    print(result["answer"])
    print("\n" + result["disclaimer"])
    if contexts:
        print("\nSources:")
        for c in contexts:
            print(f"- {c['source']} (score={c['score']})")


def main():
    if args.simple:
        simple_mode()
        return

    store = Neo4jStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
    store.verify()

    if args.construct_graph:
        stats = build_graph(
            store,
            data_path=args.data_path,
            use_llm=settings.llm_enabled,
            api_key=settings.openai_api_key,
            model=settings.model,
            clear=True,
        )
        print("Graph constructed:")
        print(stats)

    if args.inference:
        question = args.question.strip()
        if not question:
            question = open(args.prompt_file, encoding="utf-8").read().strip()
        contexts = retrieve(store, question, top_k=args.top_k)
        result = answer_question(question, contexts)
        print("\n=== Answer ===")
        print(result["answer"])
        print("\n" + result["disclaimer"])
        print("\nSources:")
        for c in contexts:
            print(f"- {c['source']} (score={c['score']})")

    if not args.construct_graph and not args.inference:
        print("Use -simple, -construct_graph, or -inference. Example:")
        print('  python run.py -simple -data_path ./data/mimic_ex -question "What is the main symptom of the patient?"')
        print("  python run.py -construct_graph -data_path ./data/mimic_ex")
        print('  python run.py -inference -question "What is the main symptom of the patient?"')

    store.close()


if __name__ == "__main__":
    main()
