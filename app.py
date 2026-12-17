import html
import streamlit as st

from src.config import settings
from src.graph_store import LocalGraphStore, Neo4jStore
from src.graph_builder import build_graph
from src.retriever import retrieve
from src.qa import answer_question

st.set_page_config(page_title="Medical Document Assistant", page_icon="🩺", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2.5rem; max-width: 980px;}
    .muted {color: #5f6b7a; font-size: 1rem; margin-bottom: 0.25rem;}
    .answer-card {
        background: #ffffff;
        border: 1px solid #e6e8eb;
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        line-height: 1.7;
        color: #1f2937;
    }
    div.stButton > button[kind="primary"] {border-radius: 10px; padding: 0.55rem 1rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("## Medical Document Assistant")
st.markdown('<p class="muted">Ask questions about your medical documents and get clear, evidence-based answers.</p>', unsafe_allow_html=True)
st.caption("For educational demonstration only. Not medical advice.")

DATA_PATH = "./data/mimic_ex"


def friendly_source_name(source: str) -> str:
    name = (source or "Document").split("/")[-1]
    return name.replace("_", " ").replace(".txt", "").strip().title() or "Document"


@st.cache_resource(show_spinner=False)
def get_store():
    # Prefer graph database when available; fall back to local mode for easy demos.
    try:
        store = Neo4jStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        store.verify()
        return store
    except Exception:
        return LocalGraphStore()


def ensure_ready(store):
    stats = store.stats()
    if stats.get("chunks", 0) == 0:
        build_graph(
            store,
            data_path=DATA_PATH,
            use_llm=settings.llm_enabled,
            api_key=settings.openai_api_key,
            model=settings.model,
            clear=True,
        )


store = get_store()
try:
    ensure_ready(store)
except Exception:
    st.error("The document service is currently unavailable. Please try again in a moment.")
    st.stop()

with st.sidebar:
    st.markdown("### Sample questions")
    for s in [
        "What is the main symptom of the patient?",
        "What medication is the diabetes patient taking?",
        "What symptoms did the asthma patient report?",
        "How old is the asthma patient?",
    ]:
        st.markdown(f"- {s}")
    st.markdown("---")
    with st.expander("Document library"):
        if st.button("Refresh documents", use_container_width=True):
            try:
                with st.spinner("Refreshing documents..."):
                    build_graph(
                        store,
                        data_path=DATA_PATH,
                        use_llm=settings.llm_enabled,
                        api_key=settings.openai_api_key,
                        model=settings.model,
                        clear=True,
                    )
                st.success("Documents refreshed.")
                st.rerun()
            except Exception:
                st.error("Unable to refresh documents right now.")

question = st.text_input("Your question", placeholder="e.g., What is the main symptom of the patient?")

if st.button("Get answer", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner("Finding the most relevant information..."):
                contexts = retrieve(store, question, top_k=3)
                result = answer_question(question, contexts)

            st.markdown("### Answer")
            answer_text = html.escape(result.get("answer", "")).replace("\n", "<br><br>")
            st.markdown(f'<div class="answer-card">{answer_text}</div>', unsafe_allow_html=True)
            st.caption(result.get("disclaimer", "For educational demonstration only. Not medical advice."))

            st.markdown("### Supporting sources")
            if not contexts:
                st.info("No relevant sources were found for this question.")
            else:
                seen = set()
                shown = 0
                for c in contexts:
                    source = c.get("source", "Document")
                    text = (c.get("text", "") or "").strip()
                    key = (source, text)
                    if not text or key in seen:
                        continue
                    seen.add(key)
                    shown += 1
                    with st.expander(friendly_source_name(source), expanded=(shown == 1)):
                        st.write(text)
                if shown == 0:
                    st.info("No relevant sources were found for this question.")
        except Exception:
            st.error("Something went wrong while answering your question. Please try again.")
