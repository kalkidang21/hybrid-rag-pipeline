"""Step 4: Exact-Word Search (BM25) over our 20 index cards."""

import re
from rank_bm25 import BM25Okapi
from src.loader import load_documents
from src.chunker import Chunk, chunk_documents


# Keeps words AND exact codes like ERR_DB_POOL_99, EXP-204, SEV-1 intact!
WORD_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:[_-][a-zA-Z0-9]+)*")


def split_into_words(text: str) -> list[str]:
    """Break a sentence into lowercase searchable words (preserving exact codes)."""
    words = WORD_PATTERN.findall(text.lower())
    result = []
    for word in words:
        result.append(word)
        # Also keep pieces of codes so both "ERR_DB_POOL_99" and "pool" match
        if "_" in word or "-" in word:
            parts = re.split(r"[_-]", word)
            result.extend(p for p in parts if len(p) > 1)
    return result


class KeywordSearcher:
    """Finds the best index cards by matching exact words (BM25 scoring)."""

    def __init__(self, cards: list[Chunk]):
        self.cards = cards
        # Turn every index card into a list of words so BM25 can score them
        word_lists = [split_into_words(card.text) for card in cards]
        self.bm25 = BM25Okapi(word_lists)

    def search(self, question: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        """Return the top_k matching index cards along with their keyword score."""
        query_words = split_into_words(question)
        scores = self.bm25.get_scores(query_words)

        # Pair each card with its score, ignore 0-score cards, sort highest first
        scored = [
            (self.cards[i], float(score))
            for i, score in enumerate(scores)
            if score > 0
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


if __name__ == "__main__":
    docs = load_documents("docs")
    cards = chunk_documents(docs)
    searcher = KeywordSearcher(cards)

    test_questions = [
        "How do I fix ERR_DB_POOL_99?",
        "What is policy EXP-204?",
        "Can I work from Japan for 3 weeks?",
    ]

    for q in test_questions:
        print(f"\nQuestion: {q}")
        hits = searcher.search(q, top_k=2)
        if not hits:
            print("  (No matches found!)")
        for rank, (card, score) in enumerate(hits, start=1):
            print(f"  #{rank} [{card.source} | {card.section}] (score={score:.2f})")
