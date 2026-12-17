import html
import streamlit as st

from src.config import settings
from src.neo4j_store import Neo4jStore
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
    .source-title {
        font-weight: 600;
        color: #1f2937;
        margin-bottom: 0.2rem;
    }
    .source-meta {
        color: #6b7280;
        font-size: 0.9rem;
    }
    div.stButton > button[kind="primary"] {
        border-radius: 10px;
        padding: 0.55rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("## Medical Document Assistant")
st.markdown(
    '<p class="muted">Ask questions about your medical documents and get clear, evidence-based answers.</p>',
    unsafe_allow_html=True,
)
st.caption("For educational demonstration only. Not medical advice.")


@st.cache_resource(show_spinner=False)
def get_store():
    return Neo4jStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)


def friendly_source_name(source: str) -> str:
    name = (source or "Document").split("/")[-1]
    return name.replace("_", " ").replace(".txt", "").strip().title() or "Document"


def ensure_ready(store: Neo4jStore) -> None:
    stats = store.stats()
    if stats.get("chunks", 0) == 0:
        build_graph(
            store,
            data_path="./data/mimic_ex",
            use_llm=settings.llm_enabled,
            api_key=settings.openai_api_key,
            model=settings.model,
            clear=True,
        )


error = None
store = None
try:
    store = get_store()
    store.verify()
    ensure_ready(store)
except Exception:
    error = "The document service is currently unavailable. Please try again in a moment."


with st.sidebar:
    st.markdown("### Sample questions")
    samples = [
        "What is the main symptom of the patient?",
        "What medication is the diabetes patient taking?",
        "What symptoms did the asthma patient report?",
    ]
    for s in samples:
        st.markdown(f"- {s}")

    st.markdown("---")
    with st.expander("Document library"):
        st.write("Reload documents if you have updated the files in the data folder.")
        if st.button("Reload documents", use_container_width=True):
            if store is None:
                st.error("Unable to reload documents right now.")
            else:
                try:
                    with st.spinner("Refreshing documents..."):
                        build_graph(
                            store,
                            data_path="./data/mimic_ex",
                            use_llm=settings.llm_enabled,
                            api_key=settings.openai_api_key,
                            model=settings.model,
                            clear=True,
                        )
                    st.success("Documents refreshed.")
                    st.rerun()
                except Exception:
                    st.error("Unable to refresh documents right now.")


if error:
    st.error(error)
    st.stop()

question = st.text_input(
    "Your question",
    placeholder="e.g., What is the main symptom of the patient?",
)

col1, col2 = st.columns([1, 5])
with col1:
    ask = st.button("Get answer", type="primary", use_container_width=True)

if ask:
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
