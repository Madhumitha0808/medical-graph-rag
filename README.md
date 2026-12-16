# Medical Graph RAG

A from-scratch **Medical Graph RAG** demo: it loads medical text documents, builds a lightweight knowledge graph, retrieves relevant evidence using graph-aware retrieval, and answers questions.

> **Demo only — not medical advice.**

## What works right now
- ✅ Runs out of the box with included sample medical documents
- ✅ No API key required (extractive demo mode)
- ✅ Optional LLM answers when `OPENAI_API_KEY` is set
- ✅ Streamlit web UI + CLI
- ✅ Automated tests + GitHub Actions CI

## Project structure
```text
.
├── app.py                      # Streamlit web app
├── data/raw/                   # Sample medical .txt documents
├── src/
│   ├── ingest/loader.py        # Load + chunk documents
│   └── graph_rag/
│       ├── graph_builder.py    # Build term/chunk graph (NetworkX + TF-IDF)
│       ├── retriever.py        # Graph-aware retrieval
│       ├── qa.py               # Extractive or LLM answer
│       └── main.py             # CLI entrypoint
├── tests/test_pipeline.py      # Basic pipeline test
└── .github/workflows/ci.yml    # CI
