import streamlit as st
from dotenv import load_dotenv

from src.ingest.loader import load_text_files, chunk_text
from src.graph_rag.graph_builder import build_graph
from src.graph_rag.retriever import retrieve
from src.graph_rag.qa import answer_question

load_dotenv()

st.set_page_config(page_title="Medical Graph RAG", page_icon="🩺", layout="wide")

st.title("🩺 Medical Graph RAG")
st.caption("Graph-aware question answering over medical documents.")
st.info("This is a portfolio demo for educational purposes only. It is not medical advice.")


@st.cache_resource(show_spinner=True)
def load_pipeline():
    docs = load_text_files("data/raw")
    chunks = []
    for doc in docs:
        for i, text in enumerate(chunk_text(doc["text"])):
            chunks.append({
                "chunk_id": f"{doc['source']}::chunk_{i}",
                "source": doc["source"],
                "text": text,
            })
    graph = build_graph([c["text"] for c in chunks])
    # rebuild graph with stable chunk ids matching metadata
    graph = build_graph([c["text"] for c in chunks])
    # map node ids (chunk_0..) to our metadata ids by rebuilding with same order
    graph = build_graph_with_ids(chunks)
    return docs, chunks, graph


def build_graph_with_ids(chunks: list[dict]):
    # small wrapper to keep chunk IDs aligned with metadata
    from src.graph_rag.graph_builder import build_graph as _build
    G = _build([c["text"] for c in chunks])
    # relabel chunk_i -> metadata chunk_id
    mapping = {}
    for i, c in enumerate(chunks):
        old = f"chunk_{i}"
        if G.has_node(old):
            mapping[old] = c["chunk_id"]
    return __import__("networkx").relabel_nodes(G, mapping)


docs, chunks, graph = load_pipeline()

with st.sidebar:
    st.header("Project overview")
    st.write("**System:** Medical Graph RAG")
    st.write(f"**Documents:** {len(docs)}")
    st.write(f"**Text chunks:** {len(chunks)}")
    st.write(f"**Graph nodes:** {graph.number_of_nodes()}")
    st.write(f"**Graph edges:** {graph.number_of_edges()}")
    st.divider()
    st.subheader("How it works")
    st.write("1. Load medical documents")
    st.write("2. Split into chunks")
    st.write("3. Build a term graph")
    st.write("4. Retrieve relevant evidence")
    st.write("5. Generate an answer")
    st.divider()
    st.subheader("Example questions")
    st.write("- What are the symptoms of diabetes?")
    st.write("- How is hypertension managed?")
    st.write("- What triggers asthma?")
    st.write("- What are complications of high blood pressure?")

query = st.text_input("Ask a question about the loaded medical documents", placeholder="e.g., What are the symptoms of asthma?")
top_k = st.slider("Evidence passages to retrieve", min_value=1, max_value=5, value=3)

if st.button("Get answer", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    elif not chunks:
        st.error("No documents found in data/raw/.")
    else:
        with st.spinner("Retrieving evidence and generating answer..."):
            results = retrieve(graph, query, chunks, top_k=top_k)
            result = answer_question(query, results)

        st.subheader("Answer")
        st.write(result["answer"])
        st.caption(f"Mode: {result['mode']}  |  {result['disclaimer']}")

        st.subheader("Supporting evidence")
        if not results:
            st.info("No relevant evidence was found for this question.")
        else:
            for i, r in enumerate(results, 1):
                label = f"Source {i}: {r['source']} (relevance: {r['score']})"
                with st.expander(label, expanded=(i == 1)):
                    st.write(r["text"])

st.divider()
st.subheader("Loaded documents")
for d in docs:
    st.write(f"- {d['source']}")
