"""Step 9 (Part 2): Local Web UI (Streamlit) for our Hybrid RAG Pipeline."""

import os
from dotenv import load_dotenv
import streamlit as st

from src.pipeline import RAGPipeline


SAMPLE_QUESTIONS = [
    "How do I fix ERR_DB_POOL_99?",
    "Can I work from Japan for 3 weeks? What form do I need?",
    "What is the EXP-204 limit for client dinners?",
    "Can I bring my dog to the office?",
]


@st.cache_resource
def load_pipeline(api_key: str) -> RAGPipeline:
    """Build RAGPipeline once and keep it in memory across button clicks."""
    return RAGPipeline(api_key=api_key, docs_folder="docs")


def get_api_key() -> str:
    """Read GEMINI_API_KEY from .env, Streamlit Cloud secrets, or the sidebar."""
    load_dotenv(".env")
    env_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if env_key and env_key != "your_api_key_here":
        return env_key

    try:
        secret_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
        if secret_key and secret_key != "your_api_key_here":
            return secret_key
    except Exception:
        pass

    return st.sidebar.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Paste key from aistudio.google.com/apikey",
        help="Loaded temporarily in memory only — never saved to disk.",
    ).strip()


def main() -> None:
    st.set_page_config(page_title="Hybrid RAG Pipeline", page_icon="🔎", layout="wide")
    st.title("🔎 Hybrid RAG Pipeline over Internal Docs")
    st.caption("BM25 Exact-Word + Gemini Semantic Search (RRF) • Cited Answers • Hallucination Check")

    # --- Sidebar: API Key & Tuning Controls ---
    st.sidebar.header("Settings")
    api_key = get_api_key()
    if not api_key:
        st.info("Add your `GEMINI_API_KEY` in `.env` (or paste it in the sidebar) to start asking questions.")
        st.stop()

    pipeline = load_pipeline(api_key)

    st.sidebar.success(f"Indexed {len(pipeline.documents)} docs -> {len(pipeline.cards)} index cards")
    with st.sidebar.expander("Loaded Documents"):
        for doc in pipeline.documents:
            st.write(f"- `{doc.source}`")

    top_k = st.sidebar.slider("Source cards to retrieve (top_k)", min_value=1, max_value=8, value=4)
    kw_weight = st.sidebar.slider("BM25 (Exact-Word) weight", min_value=0.0, max_value=2.0, value=1.0, step=0.1)
    sem_weight = st.sidebar.slider("Semantic (Meaning) weight", min_value=0.0, max_value=2.0, value=1.0, step=0.1)
    use_llm_judge = st.sidebar.checkbox(
        "Enable AI Judge (Layer 2 verification)",
        value=False,
        help="Runs an extra Gemini check on each claim to catch subtle meaning flips.",
    )

    # --- Quick Sample Question Buttons (2x2 grid so labels never truncate) ---
    st.write("**Try a sample question:**")
    for row_start in range(0, len(SAMPLE_QUESTIONS), 2):
        row_questions = SAMPLE_QUESTIONS[row_start : row_start + 2]
        cols = st.columns(2)
        for col, sample_q in zip(cols, row_questions):
            if col.button(sample_q, use_container_width=True):
                st.session_state["question"] = sample_q

    # --- Main Question Input ---
    question = st.text_input(
        "Ask a question about company policies or runbooks:",
        value=st.session_state.get("question", ""),
        placeholder="e.g. How do I fix ERR_DB_POOL_99?",
    )

    if st.button("Ask", type="primary") and question.strip():
        # Update Hybrid Search weights live without reloading embeddings
        pipeline.searcher.keyword_weight = kw_weight
        pipeline.searcher.semantic_weight = sem_weight

        with st.spinner("Searching index cards, generating cited answer, and verifying..."):
            response = pipeline.ask(question.strip(), top_k=top_k, use_llm_judge=use_llm_judge)

        cited = response.cited
        report = response.report

        # --- 1. Cited Answer ---
        st.subheader("Answer")
        st.markdown(cited.answer)

        # --- 2. Hallucination Check Badge ---
        st.subheader("Citation Verification")
        if report.is_refusal:
            st.info("PASSED — Honest refusal (information not found in company docs).")
        else:
            percent = round(report.grounded_ratio * 100)
            if report.passed:
                st.success(f"PASSED — {percent}% of claims verified against cited cards.")
            else:
                st.warning(f"FLAGGED — {percent}% grounded. Review warnings below:")
                for warning in report.warnings:
                    st.write(f"- {warning}")

        # --- 3. Retrieved Source Cards with BM25 / Semantic / RRF Ranks ---
        st.subheader(f"Retrieved Source Cards ({len(cited.sources)})")
        for idx, res in enumerate(cited.sources, start=1):
            was_cited = "Cited" if idx in cited.cited_indices else "Not cited"
            kw = f"#{res.keyword_rank}" if res.keyword_rank else "-"
            sem = f"#{res.semantic_rank}" if res.semantic_rank else "-"
            header = (
                f"[{idx}] {res.card.source} | {res.card.section} "
                f"— {was_cited} (RRF={res.rrf_score:.4f}, BM25={kw}, Semantic={sem})"
            )
            with st.expander(header, expanded=(idx in cited.cited_indices)):
                st.text(res.card.text)


if __name__ == "__main__":
    main()
