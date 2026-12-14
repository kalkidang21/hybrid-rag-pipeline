# Hybrid RAG Pipeline over Internal Docs

A step-by-step **Retrieval-Augmented Generation (RAG)** system built from scratch in Python — combining heading-aware chunking, **Hybrid Search** (BM25 exact-word + Gemini semantic embeddings merged with Reciprocal Rank Fusion), cited Gemini answers, automatic citation/hallucination verification, and a local Streamlit Web UI.

## Project Progress
- [x] Step 1: Project setup & sample internal company docs (`docs/`)
- [x] Step 2: Document loader (`src/loader.py`)
- [x] Step 3: Index-card chunker (`src/chunker.py`)
- [x] Step 4: Exact-word search — BM25 (`src/keyword_search.py`)
- [x] Step 5: Meaning search — Gemini embeddings + SHA-256 disk cache (`src/semantic_search.py`)
- [x] Step 6: Hybrid Search — Reciprocal Rank Fusion (`src/hybrid_search.py`)
- [x] Step 7: Cited AI answers — Gemini (`src/generator.py`)
- [x] Step 8: Citation verification — hallucination check (`src/verifier.py`)
- [x] Step 9: Unified pipeline & Local Web UI (`src/pipeline.py`, `app.py`)

## Architecture

```text
docs/ (.md, .txt, .pdf)
  │
  ▼  src/loader.py          Load internal documents
  ▼  src/chunker.py         Heading-aware chunking with overlap (index cards)
  │
  ├──▶ src/keyword_search.py    BM25 exact-word search (preserves codes like ERR_DB_POOL_99, EXP-204)
  └──▶ src/semantic_search.py   Gemini embeddings + cosine similarity + SHA-256 disk cache
  │
  ▼  src/hybrid_search.py   Merge ranked lists via Reciprocal Rank Fusion (RRF)
  ▼  src/generator.py       Grounded Gemini answer with inline [1], [2] citations
  ▼  src/verifier.py        Sentence-level citation check + optional AI Judge
  ▼  src/pipeline.py        Unified RAGPipeline.ask() interface
  ▼  app.py                 Interactive Streamlit Web UI
```

## Quick Start

1. **Clone the repository and create a virtual environment:**
   ```bash
   git clone https://github.com/kalkidang21/hybrid-rag-pipeline.git
   cd hybrid-rag-pipeline
   python -m venv .venv
   ```

2. **Activate the virtual environment and install dependencies:**
   - Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     pip install -r requirements.txt
     ```
   - macOS / Linux:
     ```bash
     source .venv/bin/activate
     pip install -r requirements.txt
     ```

3. **Add your free Gemini API key:**
   Copy `.env.example` to `.env` and paste your key from [Google AI Studio](https://aistudio.google.com/apikey):
   ```env
   GEMINI_API_KEY=your_real_api_key_here
   ```
   *(Note: `.env` is listed in `.gitignore` so your API key is never committed to GitHub.)*

4. **Launch the Local Web UI:**
   ```bash
   streamlit run app.py
   ```

## Run Individual Steps (CLI Demos)

Every module can also be run on its own from the project root:

```bash
python -m src.loader           # Step 2: Load docs/
python -m src.chunker          # Step 3: Preview index cards
python -m src.keyword_search   # Step 4: BM25 exact-word search (offline)
python -m src.semantic_search  # Step 5: Gemini semantic search + disk cache
python -m src.hybrid_search    # Step 6: Hybrid Search (RRF)
python -m src.generator        # Step 7: End-to-end cited answers
python -m src.verifier         # Step 8: Offline hallucination-check demo (0 API calls)
```
