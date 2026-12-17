import streamlit as st
from src.config import settings
from src.neo4j_store import Neo4jStore
from src.graph_builder import build_graph
from src.retriever import retrieve
from src.qa import answer_question

st.set_page_config(page_title="Medical Graph RAG", page_icon="🩺", layout="wide")
st.title("Medical Graph RAG")
st.caption("Graph-based medical question answering (Neo4j). For educational demonstration only, not medical advice.")

@st.cache_resource(show_spinner=False)
def get_store():
    return Neo4jStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)

store = None
error = None
stats = {}
try:
    store = get_store()
    store.verify()
    stats = store.stats()
except Exception as e:
    error = str(e)

with st.sidebar:
    st.header("Knowledge Graph")
    if stats:
        st.write(f"Documents: **{stats.get('documents',0)}**")
        st.write(f"Chunks: **{stats.get('chunks',0)}**")
        st.write(f"Entities: **{stats.get('entities',0)}**")
        st.write(f"Relationships: **{stats.get('relationships',0)}**")
    st.divider()
    data_path = st.text_input("Data path", value="./data/mimic_ex")
    if store and st.button("Build / Rebuild Graph"):
        with st.spinner("Building graph..."):
            stats = build_graph(store, data_path=data_path, use_llm=settings.llm_enabled, api_key=settings.openai_api_key, model=settings.model, clear=True)
        st.success("Graph built.")
        st.json(stats)

if error:
    st.error("Neo4j is not connected. Start Neo4j and refresh.")
    st.code(error)
    st.stop()

question = st.text_input("Ask a question", placeholder="What is the main symptom of the patient?")
top_k = st.slider("Evidence passages", 1, 5, 3)

if st.button("Search", type="primary"):
    if not question.strip():
        st.warning("Enter a question.")
    else:
        contexts = retrieve(store, question, top_k=top_k)
        result = answer_question(question, contexts)
        st.subheader("Answer")
        st.write(result["answer"])
        st.caption(result["disclaimer"])
        st.subheader("Sources")
        for c in contexts:
            with st.expander(f"{c['source']} (score: {c['score']})", expanded=True):
                st.write(c["text"])
                if c.get("entities"):
                    st.caption("Related entities: " + ", ".join(c["entities"][:10]))
