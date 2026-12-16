from dotenv import load_dotenv

from src.ingest.loader import load_text_files, chunk_text
from src.graph_rag.graph_builder import build_graph
from src.graph_rag.retriever import retrieve
from src.graph_rag.qa import answer_question


def main():
    load_dotenv()
    docs = load_text_files("data/raw")
    chunks = []
    for doc in docs:
        for i, text in enumerate(chunk_text(doc["text"])):
            chunks.append({
                "chunk_id": f"{doc['source']}::chunk_{i}",
                "source": doc["source"],
                "text": text,
            })

    if not chunks:
        print("No documents found. Add .txt files to data/raw/ and rerun.")
        return

    graph = build_graph([c["text"] for c in chunks])
    # align graph node IDs with metadata
    import networkx as nx
    mapping = {f"chunk_{i}": c["chunk_id"] for i, c in enumerate(chunks) if graph.has_node(f"chunk_{i}")}
    graph = nx.relabel_nodes(graph, mapping)

    print("Medical Graph RAG (demo)")
    print(f"Loaded documents: {len(docs)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Graph: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Ask a medical question: ").strip()
        if not query:
            continue
        if query.lower() in {"exit", "quit"}:
            break

        results = retrieve(graph, query, chunks, top_k=3)
        result = answer_question(query, results)

        print("\n=== Answer ===")
        print(result["answer"])
        print(f"\nMode: {result['mode']}")
        print(result["disclaimer"])
        print("\n=== Supporting evidence ===")
        for r in results:
            print(f"- {r['source']} (relevance: {r['score']})")
        print()


if __name__ == "__main__":
    main()
