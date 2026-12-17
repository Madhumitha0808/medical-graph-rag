# Medical Graph RAG

A from-scratch Medical Graph RAG system you can run in GitHub Codespaces. It ingests medical documents, builds a knowledge graph (entities/relations), retrieves relevant evidence using the graph, and answers questions.

Inspired by the Medical Graph RAG paper/project: https://github.com/ImprintLab/Medical-Graph-RAG (Wu et al., 2024/ACL 2025). This is an independent implementation (not a copy of that repository).

## Features
- Document ingestion and chunking
- Entity/relation extraction (rule-based by default, optional LLM mode)
- Graph construction and graph-aware retrieval
- Neo4j mode for full graph database usage
- Local mode for quick run without Neo4j
- CLI and clean web UI
- Tests and GitHub Actions CI

## Quick start (local mode, no Neo4j required)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python run.py -simple -data_path ./data/mimic_ex -question "What is the main symptom of the patient?"
