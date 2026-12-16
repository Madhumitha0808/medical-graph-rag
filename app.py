import streamlit as st
from src.config import settings
from src.graph_rag.graph_store import GraphStore
from src.graph_rag.pipeline import ingest_documents
from src.graph_rag.retriever import retrieve
from src.graph_rag.qa import answer_question

st.set_page_config(page_title="Medical Graph RAG", page_icon="🩺", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1100px;}
    .small-muted {color: #6b7280; font-size: 0.92rem;}
    .answer-box {padding: 1rem 1.1rem; border: 1px solid #e5e7eb; border-radius: 12px; background: #ffffff;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Medical Graph RAG")
st.markdown(
    '<p class="small-muted">Evidence-based answers from medical documents using a knowledge graph.</p>',
    unsafe_allow_html=True,
)
st.caption("For educational demonstration only. Not medical advice.")


@st.cache_resource(show_spinner=False)
def get_store():
    return GraphStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)


def ensure_data(store: GraphStore):
    stats = store.stats()
    if stats.get("chunks", 0) == 0:
        stats = ingest_documents(
            store,
            data_dir="data/raw",
            use_llm=settings.llm_enabled,
            api_key=settings.openai_api_key,
            model=settings.model,
        )
    return stats


error = None
stats = {}
store = None
try:
    store = get_store()
    store.verify()
    stats = ensure_data(store)
except Exception as e:
    error = str(e)

with st.sidebar:
    st.header("About")
    st.write(
        "This app builds a knowledge graph from medical documents and retrieves relevant evidence to answer questions."
    )

    if stats:
        st.divider()
        st.subheader("Knowledge Base")
        st.write(f"Documents: **{stats.get('documents', 0)}**")
        st.write(f"Text sections: **{stats.get('chunks', 0)}**")
        st.write(f"Medical terms: **{stats.get('entities', 0)}**")
        st.write(f"Connections: **{stats.get('relationships', 0)}**")

    st.divider()
    st.subheader("Sample questions")
    st.markdown("- What are the symptoms of asthma?")
    st.markdown("- How is hypertension managed?")
    st.markdown("- What are common symptoms of diabetes?")
    st.markdown("- What are complications of high blood pressure?")

    st.divider()
    with st.expander("Manage data"):
        st.write("Reloads documents from `data/raw/` and rebuilds the knowledge graph.")
        if store and st.button("Rebuild knowledge graph"):
            with st.spinner("Rebuilding knowledge graph..."):
                stats = ingest_documents(
                    store,
                    data_dir="data/raw",
                    use_llm=settings.llm_enabled,
                    api_key=settings.openai_api_key,
                    model=settings.model,
                )
                st.success("Knowledge graph rebuilt.")
                st.rerun()

if error:
    st.error("Unable to connect to the knowledge graph service. Please make sure Neo4j is running.")
    with st.expander("Technical details"):
        st.code(error)
    st.stop()

query = st.text_input(
    "Ask a question",
    placeholder="e.g., What are the symptoms of asthma?",
    label_visibility="visible",
)

col1, col2 = st.columns([1, 5])
with col1:
    ask = st.button("Search", type="primary", use_container_width=True)
with col2:
    top_k = st.selectbox("Evidence passages", [1, 2, 3, 4, 5], index=2, label_visibility="collapsed")

if ask:
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Searching medical documents..."):
            results = retrieve(store, query, top_k=top_k)
            result = answer_question(query, results)

        st.subheader("Answer")
        st.markdown(f'<div class="answer-box">{result["answer"].replace(chr(10), "<br><br>")}</div>', unsafe_allow_html=True)
        st.caption(result["disclaimer"])

        st.subheader("Sources")
        if not results:
            st.info("No relevant sources were found for this question.")
        else:
            for i, r in enumerate(results, 1):
                source_name = r.get("source", "Unknown source")
                with st.expander(f"{source_name}", expanded=(i == 1)):
                    st.write(r.get("text", ""))
                    entities = [e for e in r.get("entities", []) if e]
                    if entities:
                        st.caption("Key terms: " + ", ".join(entities[:8]))

st.divider()
st.subheader("Documents in knowledge base")
try:
    docs = __import__("src.ingest.loader", fromlist=["load_text_files"]).load_text_files("data/raw")
    if docs:
        for d in docs:
            st.markdown(f"- {d['source']}")
    else:
        st.write("No documents found.")
except Exception:
    st.write("No documents found.")
