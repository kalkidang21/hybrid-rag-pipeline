"""Step 7: Cited AI Answers — builds grounded prompts and generates cited answers with Gemini."""

from dataclasses import dataclass
import os
import re
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.loader import load_documents
from src.chunker import chunk_documents
from src.hybrid_search import HybridSearcher, SearchResult


GENERATION_MODEL = "gemini-3.5-flash-lite"


SYSTEM_INSTRUCTION = """You are a helpful internal company assistant.
Answer the user's question using ONLY the numbered source cards provided below.

Strict rules:
1. Every factual statement must end with an inline citation like [1] or [1][2] matching the source card number.
2. Never invent policies, numbers, codes, or procedures that are not explicitly in the source cards.
3. If the source cards do not contain enough information to answer the question, clearly say:
   "I couldn't find that information in the provided company documents."
4. Keep the answer clear, concise, and well-structured.
"""

CITATION_PATTERN = re.compile(r"\[(\d+)\]")


@dataclass
class CitedAnswer:
    """Holds Gemini's cited answer along with the exact source cards used."""
    question: str
    answer: str
    sources: list[SearchResult]
    cited_indices: list[int]


def build_context(results: list[SearchResult]) -> str:
    """Format retrieved index cards as a numbered evidence list: [1], [2], ..."""
    blocks = []
    for idx, res in enumerate(results, start=1):
        card = res.card
        blocks.append(f"[{idx}] Source: {card.source} | Section: {card.section}\n{card.text}")
    return "\n\n---\n\n".join(blocks)


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Combine the numbered source cards and the user's question into one prompt."""
    context = build_context(results)
    return (
        f"Source Cards:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer (with inline citations like [1]):"
    )


def extract_cited_indices(answer_text: str) -> list[int]:
    """Find every unique citation number like [1], [2] that appears in the answer."""
    seen: list[int] = []
    for match in CITATION_PATTERN.findall(answer_text):
        num = int(match)
        if num not in seen:
            seen.append(num)
    return seen


class AnswerGenerator:
    """Sends the question + numbered source cards to Gemini to get a cited answer."""

    def __init__(
        self,
        api_key: str,
        model: str = GENERATION_MODEL,
        temperature: float = 0.2,
    ):
        self.client = genai.Client(api_key=api_key)
        self.model = model
        self.temperature = temperature

    def generate(self, question: str, results: list[SearchResult]) -> CitedAnswer:
        """Generate a grounded, cited answer from the retrieved SearchResults."""
        # If Hybrid Search returned zero cards, don't waste an API call or risk guessing
        if not results:
            return CitedAnswer(
                question=question,
                answer="I couldn't find any relevant company documents for that question.",
                sources=[],
                cited_indices=[],
            )

        prompt = build_prompt(question, results)
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=self.temperature,
            ),
        )

        answer_text = (response.text or "").strip()
        if not answer_text:
            answer_text = "I couldn't generate an answer from the provided company documents."

        cited_indices = extract_cited_indices(answer_text)
        return CitedAnswer(
            question=question,
            answer=answer_text,
            sources=results,
            cited_indices=cited_indices,
        )


def format_sources_legend(cited: CitedAnswer) -> str:
    """Build a readable list of the numbered sources that Gemini cited."""
    lines = []
    for idx in cited.cited_indices:
        if 1 <= idx <= len(cited.sources):
            card = cited.sources[idx - 1].card
            lines.append(f"  [{idx}] {card.source} | {card.section}")
        else:
            lines.append(f"  [{idx}] (WARNING: invalid citation index!)")
    return "\n".join(lines) if lines else "  (No sources cited)"


if __name__ == "__main__":
    load_dotenv(".env")
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key == "your_api_key_here":
        print("Missing GEMINI_API_KEY in .env! Add your free key from https://aistudio.google.com/apikey")
        raise SystemExit(1)

    docs = load_documents("docs")
    cards = chunk_documents(docs)
    searcher = HybridSearcher(cards, api_key=api_key)
    generator = AnswerGenerator(api_key=api_key)

    test_questions = [
        "Can I work from Japan for 3 weeks? What form do I need?",
        "How do I fix ERR_DB_POOL_99?",
        "What is NovaGrid's policy on bringing pets to the office?",
    ]

    for q in test_questions:
        print("\n" + "=" * 60)
        print(f"Question: {q}")
        hits = searcher.search(q, top_k=4)
        result = generator.generate(q, hits)
        print(f"\nAnswer:\n{result.answer}")
        print(f"\nSources Cited:\n{format_sources_legend(result)}")
