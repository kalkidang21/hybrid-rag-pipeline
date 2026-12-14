"""Step 9 (Part 1): Unified RAG Pipeline — connects Steps 2 through 8 into one easy class."""

from dataclasses import dataclass
from pathlib import Path

from src.loader import Document, load_documents
from src.chunker import Chunk, chunk_documents
from src.hybrid_search import HybridSearcher
from src.generator import AnswerGenerator, CitedAnswer
from src.verifier import CitationVerifier, VerificationReport


@dataclass
class RAGResponse:
    """Everything returned for one user question: cited answer + verification report."""
    cited: CitedAnswer
    report: VerificationReport


class RAGPipeline:
    """Runs the complete Hybrid RAG pipeline: Load -> Chunk -> Hybrid Search -> Answer -> Verify."""

    def __init__(
        self,
        api_key: str,
        docs_folder: str | Path = "docs",
        cache_path: str | Path = "data/index.json",
        keyword_weight: float = 1.0,
        semantic_weight: float = 1.0,
    ):
        self.docs_folder = Path(docs_folder)
        self.documents: list[Document] = load_documents(self.docs_folder)
        self.cards: list[Chunk] = chunk_documents(self.documents)

        self.searcher = HybridSearcher(
            cards=self.cards,
            api_key=api_key,
            cache_path=cache_path,
            keyword_weight=keyword_weight,
            semantic_weight=semantic_weight,
        )
        self.generator = AnswerGenerator(api_key=api_key)
        self.verifier = CitationVerifier(api_key=api_key)

    def ask(
        self,
        question: str,
        top_k: int = 4,
        use_llm_judge: bool = False,
    ) -> RAGResponse:
        """Answer a question with citations and run the hallucination check."""
        hits = self.searcher.search(question, top_k=top_k)
        cited = self.generator.generate(question, hits)
        report = self.verifier.verify(cited, use_llm_judge=use_llm_judge)
        return RAGResponse(cited=cited, report=report)
