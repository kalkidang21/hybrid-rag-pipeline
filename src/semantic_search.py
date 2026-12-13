"""Step 5: Meaning Search (Semantic Embeddings + Cosine Similarity + Disk Cache)."""

import hashlib
import json
import math
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.loader import load_documents
from src.chunker import Chunk, chunk_documents


EMBEDDING_MODEL = "gemini-embedding-001"


def hash_text(text: str) -> str:
    """Create a unique fingerprint (SHA-256) for a chunk's text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Measure how close two meaning vectors are (-1.0 = opposite, 1.0 = identical)."""
    dot_product = 0.0
    norm_a = 0.0
    norm_b = 0.0

    for a, b in zip(vec_a, vec_b):
        dot_product += a * b
        norm_a += a * a
        norm_b += b * b

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (math.sqrt(norm_a) * math.sqrt(norm_b))


class SemanticSearcher:
    """Finds the best index cards by comparing their meaning (Gemini Embeddings)."""

    def __init__(
        self,
        cards: list[Chunk],
        api_key: str,
        cache_path: str | Path = "data/index.json",
    ):
        self.cards = cards
        self.client = genai.Client(api_key=api_key)
        self.cache_path = Path(cache_path)
        self.cache = self._load_cache()

        # Convert all 20 index cards into meaning vectors (reusing disk cache if possible)
        self.card_vectors = self._embed_all_cards(cards)

    def _load_cache(self) -> dict[str, list[float]]:
        """Load previously saved vectors from data/index.json so we skip repeat API calls."""
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if data.get("model") == EMBEDDING_MODEL:
                return data.get("vectors", {})
        except (json.JSONDecodeError, OSError):
            pass
        return {}

    def _save_cache(self) -> None:
        """Save computed vectors to data/index.json for next time."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"model": EMBEDDING_MODEL, "vectors": self.cache}
        self.cache_path.write_text(json.dumps(payload), encoding="utf-8")

    def _embed_all_cards(self, cards: list[Chunk]) -> list[list[float]]:
        """Embed any cards not already in the cache, then return all vectors in order."""
        card_hashes = []
        missing_texts = []
        missing_hashes = []

        for card in cards:
            fingerprint = hash_text(card.text)
            card_hashes.append(fingerprint)
            if fingerprint not in self.cache:
                missing_texts.append(card.text)
                missing_hashes.append(fingerprint)

        # Only call Gemini API for cards we haven't embedded before!
        if missing_texts:
            print(f"Calling Gemini Embedding API for {len(missing_texts)} new card(s)...")
            response = self.client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=missing_texts,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
            )
            for fingerprint, emb in zip(missing_hashes, response.embeddings):
                self.cache[fingerprint] = list(emb.values)
            self._save_cache()
        else:
            print("Loaded all card vectors from local cache (0 API calls needed!).")

        vectors = []
        for fingerprint in card_hashes:
            vectors.append(self.cache[fingerprint])
        return vectors

    def embed_question(self, question: str) -> list[float]:
        """Convert one user question into a meaning vector."""
        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=question,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        return list(response.embeddings[0].values)

    def search(self, question: str, top_k: int = 3) -> list[tuple[Chunk, float]]:
        """Return the top_k index cards whose meaning is closest to the question."""
        question_vec = self.embed_question(question)

        scored = []
        for i in range(len(self.cards)):
            similarity = cosine_similarity(question_vec, self.card_vectors[i])
            scored.append((self.cards[i], similarity))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


if __name__ == "__main__":
    load_dotenv(".env")
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_api_key_here":
        print("Missing GEMINI_API_KEY in .env! Add your free key from https://aistudio.google.com/apikey")
        raise SystemExit(1)

    docs = load_documents("docs")
    cards = chunk_documents(docs)
    searcher = SemanticSearcher(cards, api_key=api_key)

    test_questions = [
        "Can I work from Japan for 3 weeks?",
        "What happens if our website completely crashes?",
        "How do I fix ERR_DB_POOL_99?",
    ]

    for q in test_questions:
        print(f"\nQuestion: {q}")
        hits = searcher.search(q, top_k=2)
        for rank, (card, score) in enumerate(hits, start=1):
            print(f"  #{rank} [{card.source} | {card.section}] (similarity={score:.3f})")
