"""Step 8: Citation Verification — checks whether every claim in Gemini's answer is backed by its cited cards."""

from dataclasses import dataclass, field

from src.generator import CITATION_PATTERN, CitedAnswer


REFUSAL_PHRASES = [
    "couldn't find that information",
    "could not find that information",
    "couldn't find any relevant company documents",
    "not mentioned in the provided",
    "do not contain enough information",
]


@dataclass
class ClaimCheck:
    """Verification result for one sentence from the AI's answer."""
    sentence: str
    cited_indices: list[int] = field(default_factory=list)
    invalid_indices: list[int] = field(default_factory=list)
    missing_facts: list[str] = field(default_factory=list)
    supported: bool = False
    reason: str = ""


@dataclass
class VerificationReport:
    """Final pass/fail hallucination report for the whole answer."""
    passed: bool
    is_refusal: bool
    grounded_ratio: float
    claims: list[ClaimCheck] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def is_refusal_answer(answer_text: str) -> bool:
    """Return True if Gemini honestly said the docs don't have the answer."""
    lowered = answer_text.lower()
    for phrase in REFUSAL_PHRASES:
        if phrase in lowered:
            return True
    return False


def split_into_claims(answer_text: str) -> list[str]:
    """Break Gemini's answer into a list of individual sentences."""
    claims = []
    for raw_line in answer_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Remove leading bullet symbols like "- " or "* "
        if line.startswith(("- ", "* ", "• ")):
            line = line[2:].strip()

        # Split a paragraph into separate sentences on ". "
        for sentence in line.split(". "):
            cleaned = sentence.strip()
            if len(cleaned) >= 10:
                claims.append(cleaned)
    return claims


def extract_numbers_and_codes(sentence: str) -> list[str]:
    """Pull out numbers ($110, 30) and policy/error codes (EXP-204, ERR_DB_POOL_99)."""
    # First erase [1], [2] so citation numbers aren't treated as facts
    clean = CITATION_PATTERN.sub("", sentence)

    facts = []
    for raw_word in clean.split():
        # Strip punctuation like periods, commas, and parentheses from the edges
        word = raw_word.strip(".,;:!?()[]*\"'")
        if not word:
            continue

        # If the word contains any digit (0-9), it's a number, dollar amount, or code!
        has_digit = False
        for ch in word:
            if ch.isdigit():
                has_digit = True
                break

        if has_digit and word.lower() not in facts:
            facts.append(word.lower())
    return facts
