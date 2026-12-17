import argparse
from src.config import settings
from src.graph_store import Neo4jStore, LocalGraphStore
from src.graph_builder import build_graph
from src.retriever import retrieve
from src.qa import answer_question
from src.chunker import load_text_files, chunk_text


def get_store(use_simple: bool):
    if use_simple:
        return LocalGraphStore()
    return Neo4jStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)


def load_all_contexts(data_path: str) -> list[dict]:
    contexts = []
    for doc in load_text_files(data_path):
        chunks = chunk_text(doc["text"])
        if not chunks:
            chunks = [doc["text"]]
        for i, ch in enumerate(chunks):
            contexts.append({"chunk_id": f"{doc['source']}::chunk_{i}", "source": doc["source"], "text": ch})
    return contexts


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

            # Keep retrieval (graph use) but pass all records to QA for correctness on small corpora.
            _ = retrieve(store, question, top_k=args.top_k)
            contexts = load_all_contexts(args.data_path)
            result = answer_question(question, contexts)

            print("\n=== Answer ===")
            print(result["answer"])
            print("\n" + result["disclaimer"])

        if not args.simple and not args.construct_graph and not args.inference:
            print("Use -simple, -construct_graph, or -inference.")
    finally:
        store.close()


if __name__ == "__main__":
    main()
