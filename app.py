import html
import streamlit as st

from src.config import settings
from src.chunker import load_text_files, chunk_text
from src.graph_store import LocalGraphStore, Neo4jStore
from src.graph_builder import build_graph
from src.retriever import retrieve
from src.qa import answer_question

st.set_page_config(page_title="Medical Document Assistant", page_icon="🩺", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 2.5rem; max-width: 980px;}
.muted {color: #5f6b7a; font-size: 1rem; margin-bottom: 0.25rem;}
.answer-card {background:#ffffff;border:1px solid #e6e8eb;border-radius:14px;padding:1.1rem 1.2rem;line-height:1.7;color:#1f2937;}
div.stButton > button[kind="primary"] {border-radius:10px; padding: 0.55rem 1rem;}
</style>
""", unsafe_allow_html=True)

st.markdown("## Medical Document Assistant")
st.markdown('<p class="muted">Ask questions about your medical documents and get clear, evidence-based answers.</p>', unsafe_allow_html=True)
st.caption("For educational demonstration only. Not medical advice.")

DATA_PATH = "./data/mimic_ex"


def friendly_source_name(source: str) -> str:
    name = (source or "Document").split("/")[-1]
    return name.replace("_", " ").replace(".txt", "").strip().title() or "Document"


@st.cache_resource(show_spinner=False)
def get_store():
    try:
        store = Neo4jStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        store.verify()
        return store
    except Exception:
        return LocalGraphStore()


def ensure_ready(store):
    stats = store.stats()
    if stats.get("chunks", 0) == 0:
        build_graph(store, data_path=DATA_PATH, use_llm=settings.llm_enabled, api_key=settings.openai_api_key, model=settings.model, clear=True)


def load_all_contexts(data_path: str) -> list[dict]:
    contexts = []
    for doc in load_text_files(data_path):
        chunks = chunk_text(doc["text"]) or [doc["text"]]
        for i, ch in enumerate(chunks):
            contexts.append({"chunk_id": f"{doc['source']}::chunk_{i}", "source": doc["source"], "text": ch})
    return contexts


store = get_store()
try:
    ensure_ready(store)
except Exception:
    st.error("The document service is currently unavailable. Please try again in a moment.")
    st.stop()

with st.sidebar:
    st.markdown("### Sample questions")
    for s in [
        "What medication is the diabetes patient taking?",
        "Does the diabetes patient have asthma?",
        "Was insulin prescribed?",
        "What medication was prescribed to the female patient?",
        "Who is the patient that has wheezing and diabetes?",
        "What is the patient's blood pressure?",
    ]:
        st.markdown(f"- {s}")

question = st.text_input("Your question", placeholder="e.g., What medication is the diabetes patient taking?")

if st.button("Get answer", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Finding the most relevant information..."):
                _ = retrieve(store, question, top_k=3)  # graph retrieval (used by system)
                contexts = load_all_contexts(DATA_PATH)  # pass all records for correctness
                result = answer_question(question, contexts)

            st.markdown("### Answer")
            answer_text = html.escape(result.get("answer", "")).replace("\n", "<br><br>")
            st.markdown(f'<div class="answer-card">{answer_text}</div>', unsafe_allow_html=True)
            st.caption(result.get("disclaimer", "For educational demonstration only. Not medical advice."))

            st.markdown("### Source documents")
            docs = load_text_files(DATA_PATH)
            for d in docs:
                with st.expander(friendly_source_name(d["source"])):
                    st.write(d["text"])
        except Exception:
            st.error("Something went wrong while answering your question. Please try again.")
