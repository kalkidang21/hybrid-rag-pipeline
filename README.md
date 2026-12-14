# Hybrid RAG Pipeline over Internal Docs

A step-by-step Retrieval-Augmented Generation (RAG) system built from scratch in Python — with smart chunking, hybrid search (keyword + semantic), cited Gemini answers, and citation verification.

## Project Progress
- [x] Step 1: Project setup & sample internal company docs (`docs/`)
- [x] Step 2: Document loader (`src/loader.py`)
- [x] Step 3: Index-card chunker (`src/chunker.py`)
- [x] Step 4: Exact-word search (`src/keyword_search.py`)
- [x] Step 5: Meaning search (`src/semantic_search.py`)
- [x] Step 6: Hybrid Search (Reciprocal Rank Fusion) (`src/hybrid_search.py`)
- [x] Step 7: Cited AI answers (Gemini) (`src/generator.py`)
- [x] Step 8: Citation verification (hallucination check) (`src/verifier.py`)
- [ ] Step 9: Local Web UI
