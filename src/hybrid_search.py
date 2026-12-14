"""Step 6: Hybrid Search — merges Exact-Word (BM25) + Meaning (Semantic) with Reciprocal Rank Fusion (RRF)."""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv

from src.loader import load_documents
from src.chunker import Chunk, chunk_documents
from src.keyword_search import KeywordSearcher
from src.semantic_search import SemanticSearcher


@dataclass
class SearchResult:
    """One ranked index card produced by Hybrid Search (RRF)."""
    card: Chunk
    rrf_score: float
    keyword_rank: int | None = None
    semantic_rank: int | None = None
    keyword_score: float | None = None
    semantic_score: float | None = None


def reciprocal_rank_fusion(
    keyword_hits: list[tuple[Chunk, float]],
    semantic_hits: list[tuple[Chunk, float]],
    k: int = 60,
    keyword_weight: float = 1.0,
    semantic_weight: float = 1.0,
) -> list[SearchResult]:
    """Combine two ranked lists using Reciprocal Rank Fusion (RRF).

    Formula for each card:
        RRF_score = keyword_weight / (k + keyword_rank)
                  + semantic_weight / (k + semantic_rank)

    Cards ranked near the top by BOTH searchers get boosted to #1.
    Cards found by only one searcher still appear using that searcher's rank.
    """
    fused: dict[str, SearchResult] = {}

    # 1. Add scores from Exact-Word (BM25) rankings
    for rank, (card, score) in enumerate(keyword_hits, start=1):
        entry = fused.get(card.chunk_id)
        if entry is None:
            entry = SearchResult(card=card, rrf_score=0.0)
            fused[card.chunk_id] = entry
        entry.rrf_score += keyword_weight / (k + rank)
        entry.keyword_rank = rank
        entry.keyword_score = score

    # 2. Add scores from Meaning (Semantic) rankings
    for rank, (card, score) in enumerate(semantic_hits, start=1):
        entry = fused.get(card.chunk_id)
        if entry is None:
            entry = SearchResult(card=card, rrf_score=0.0)
            fused[card.chunk_id] = entry
        entry.rrf_score += semantic_weight / (k + rank)
        entry.semantic_rank = rank
        entry.semantic_score = score

    # 3. Sort highest combined RRF score first
    results = list(fused.values())
    results.sort(key=lambda item: item.rrf_score, reverse=True)
    return results


class HybridSearcher:
    """Runs KeywordSearcher + SemanticSearcher and merges results with RRF."""

    def __init__(
        self,
        cards: list[Chunk],
        api_key: str,
        cache_path: str | Path = "data/index.json",
        rrf_k: int = 60,
        keyword_weight: float = 1.0,
        semantic_weight: float = 1.0,
    ):
        self.cards = cards
        self.keyword_searcher = KeywordSearcher(cards)
        self.semantic_searcher = SemanticSearcher(cards, api_key=api_key, cache_path=cache_path)
        self.rrf_k = rrf_k
        self.keyword_weight = keyword_weight
        self.semantic_weight = semantic_weight

    def search(self, question: str, top_k: int = 5, candidate_k: int = 10) -> list[SearchResult]:
        """Return the top_k best index cards combining exact-word and meaning search."""
        fetch_k = max(candidate_k, top_k)
        keyword_hits = self.keyword_searcher.search(question, top_k=fetch_k)
        semantic_hits = self.semantic_searcher.search(question, top_k=fetch_k)

        merged = reciprocal_rank_fusion(
            keyword_hits=keyword_hits,
            semantic_hits=semantic_hits,
            k=self.rrf_k,
            keyword_weight=self.keyword_weight,
            semantic_weight=self.semantic_weight,
        )
        return merged[:top_k]


if __name__ == "__main__":
    load_dotenv(".env")
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_api_key_here":
        print("Missing GEMINI_API_KEY in .env! Add your free key from https://aistudio.google.com/apikey")
        raise SystemExit(1)

    docs = load_documents("docs")
    cards = chunk_documents(docs)
    searcher = HybridSearcher(cards, api_key=api_key)

    test_questions = [
        "How do I fix ERR_DB_POOL_99?",
        "Can I work from Japan for 3 weeks?",
        "What is the policy EXP-204 rule for client dinners?",
        "What happens if our website completely crashes?",
    ]

    for q in test_questions:
        print(f"\nQuestion: {q}")
        hits = searcher.search(q, top_k=3)
        for rank, res in enumerate(hits, start=1):
            kw = f"#{res.keyword_rank}" if res.keyword_rank else "-"
            sem = f"#{res.semantic_rank}" if res.semantic_rank else "-"
            print(
                f"  #{rank} [{res.card.source} | {res.card.section}] "
                f"(RRF={res.rrf_score:.4f} | BM25={kw}, Semantic={sem})"
            )
