# Medical Graph RAG

A from-scratch Medical Graph RAG system (Codespaces-ready): ingest medical documents, build a knowledge graph in Neo4j (entities/relations), retrieve graph-relevant evidence, and answer questions.

Inspired by the Medical Graph RAG paper/system: https://github.com/ImprintLab/Medical-Graph-RAG (Wu et al., ACL 2025). This is an independent from-scratch implementation, not a copy of that repository.

## Features
- Document ingestion + chunking
- Entity/relation extraction (rule-based by default; optional OpenAI LLM mode)
- Neo4j knowledge graph storage
- Graph-aware retrieval
- Evidence-grounded answers
- CLI + Streamlit web UI
- Docker Compose for Neo4j
- Tests + CI

## Quick start (Codespaces)
1. Install deps
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
