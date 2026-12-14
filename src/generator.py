"""Step 7: Cited AI Answers — builds grounded prompts and generates cited answers with Gemini."""

from dataclasses import dataclass
import re

from src.hybrid_search import SearchResult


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
