"""Step 8: Citation Verification — checks whether every claim in Gemini's answer is backed by its cited cards."""

from dataclasses import dataclass, field
import json
from google import genai
from google.genai import types

from src.loader import load_documents
from src.chunker import chunk_documents
from src.hybrid_search import SearchResult
from src.generator import (
    CITATION_PATTERN,
    GENERATION_MODEL,
    CitedAnswer,
    extract_cited_indices,
)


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


JUDGE_PROMPT = """You are a strict fact-checker.
Decide if the Claim below is fully supported by the Source Card(s).
Watch carefully for flipped meanings (like dropping the word "not") or invented details.

Reply ONLY with valid JSON in this exact format:
{{"supported": true, "reason": "short explanation"}}

Source Card(s):
{source_text}

Claim:
{claim}
"""


class CitationVerifier:
    """Checks every sentence in a CitedAnswer to catch hallucinations and bad citations."""

    def __init__(self, api_key: str | None = None, model: str = GENERATION_MODEL):
        self.client = genai.Client(api_key=api_key) if api_key else None
        self.model = model

    def _judge_with_gemini(self, claim: str, source_text: str) -> tuple[bool, str]:
        """Optional Layer 2 check: ask Gemini (temperature=0.0) if the source supports the claim."""
        prompt = JUDGE_PROMPT.format(source_text=source_text, claim=claim)
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            ),
        )
        try:
            verdict = json.loads((response.text or "").strip())
            return bool(verdict.get("supported", False)), str(verdict.get("reason", ""))
        except json.JSONDecodeError:
            return False, "AI judge returned unreadable JSON"

    def _check_single_claim(
        self,
        sentence: str,
        cited: CitedAnswer,
        use_llm_judge: bool,
    ) -> ClaimCheck:
        """Run our 4 verification checks on one sentence."""
        indices = extract_cited_indices(sentence)
        valid_indices = []
        invalid_indices = []

        for idx in indices:
            if 1 <= idx <= len(cited.sources):
                valid_indices.append(idx)
            else:
                invalid_indices.append(idx)

        # Check 1: Fake/out-of-range citation numbers like [9]
        if invalid_indices:
            return ClaimCheck(
                sentence=sentence,
                cited_indices=indices,
                invalid_indices=invalid_indices,
                supported=False,
                reason=f"Invalid citation index: {invalid_indices}",
            )

        # Check 2: Sentence forgot to cite any card
        if not valid_indices:
            return ClaimCheck(
                sentence=sentence,
                cited_indices=[],
                supported=False,
                reason="Missing citation [N]",
            )

        # Combine text of all cards cited by this sentence
        cited_cards_text = "\n\n".join(
            cited.sources[idx - 1].card.text for idx in valid_indices
        )
        normalized_source = cited_cards_text.lower().replace(",", "")

        # Check 3: Every number, dollar amount, and code must appear in the cited card(s)
        facts = extract_numbers_and_codes(sentence)
        missing_facts = []
        for fact in facts:
            if fact.replace(",", "") not in normalized_source:
                missing_facts.append(fact)

        if missing_facts:
            return ClaimCheck(
                sentence=sentence,
                cited_indices=valid_indices,
                missing_facts=missing_facts,
                supported=False,
                reason=f"Fact(s) not found in cited card: {missing_facts}",
            )

        # Check 4 (Optional): Ask Gemini Judge to catch flipped meanings (e.g. missing "NOT")
        if use_llm_judge and self.client is not None:
            is_supported, judge_reason = self._judge_with_gemini(sentence, cited_cards_text)
            return ClaimCheck(
                sentence=sentence,
                cited_indices=valid_indices,
                supported=is_supported,
                reason=judge_reason or ("Verified by AI judge" if is_supported else "Rejected by AI judge"),
            )

        return ClaimCheck(
            sentence=sentence,
            cited_indices=valid_indices,
            supported=True,
            reason="Verified against cited card(s)",
        )

    def verify(self, cited: CitedAnswer, use_llm_judge: bool = False) -> VerificationReport:
        """Verify all claims in a CitedAnswer and return a VerificationReport."""
        # If Gemini honestly said "I couldn't find that", it's safe (not a hallucination!)
        if is_refusal_answer(cited.answer):
            return VerificationReport(
                passed=True,
                is_refusal=True,
                grounded_ratio=1.0,
                claims=[],
                warnings=[],
            )

        sentences = split_into_claims(cited.answer)
        if not sentences:
            return VerificationReport(
                passed=False,
                is_refusal=False,
                grounded_ratio=0.0,
                claims=[],
                warnings=["Answer contained no verifiable claims."],
            )

        claim_checks = []
        warnings = []
        supported_count = 0

        for sentence in sentences:
            check = self._check_single_claim(sentence, cited, use_llm_judge=use_llm_judge)
            claim_checks.append(check)
            if check.supported:
                supported_count += 1
            else:
                warnings.append(f"{check.reason} -> \"{sentence}\"")

        grounded_ratio = supported_count / len(claim_checks)
        return VerificationReport(
            passed=(len(warnings) == 0),
            is_refusal=False,
            grounded_ratio=grounded_ratio,
            claims=claim_checks,
            warnings=warnings,
        )


def format_verification_report(report: VerificationReport) -> str:
    """Turn a VerificationReport into a clean, human-readable summary."""
    if report.is_refusal:
        return "Verification: PASSED (honest refusal — no hallucination)"

    percent = round(report.grounded_ratio * 100)
    status = "PASSED" if report.passed else "FLAGGED"
    lines = [f"Verification: {status} ({percent}% grounded)"]
    for warning in report.warnings:
        lines.append(f"  - {warning}")
    return "\n".join(lines)


if __name__ == "__main__":
    # Offline demo: uses your real docs/ cards (0 API calls needed!)
    docs = load_documents("docs")
    cards = chunk_documents(docs)

    # Grab the EXP-204 card from docs/expense_reimbursement.md
    meals_card = next(c for c in cards if "EXP-204" in c.text)
    sample_sources = [SearchResult(card=meals_card, rrf_score=0.032)]

    verifier = CitationVerifier()

    # Case 1: Accurate, properly cited answer
    good_answer = CitedAnswer(
        question="What is the client dinner limit under EXP-204?",
        answer=(
            "Under EXP-204, individual travel meals are capped at $85 per day [1]. "
            "Client dinners have a soft cap of $110 per person [1]."
        ),
        sources=sample_sources,
        cited_indices=[1],
    )

    # Case 2: Hallucinated answer (wrong price, uncited claim, and fake citation [9])
    bad_answer = CitedAnswer(
        question="What is the client dinner limit under EXP-204?",
        answer=(
            "Client dinners have a cap of $500 per person [1]. "
            "Free wine is always covered by Finance. "
            "Team offsites happen every Friday [9]."
        ),
        sources=sample_sources,
        cited_indices=[1, 9],
    )

    # Case 3: Honest refusal for a question not in the docs
    refusal_answer = CitedAnswer(
        question="Can I bring my dog to the office?",
        answer="I couldn't find that information in the provided company documents.",
        sources=sample_sources,
        cited_indices=[],
    )

    for label, sample in [
        ("Case 1 — Good Cited Answer", good_answer),
        ("Case 2 — Hallucinated Answer", bad_answer),
        ("Case 3 — Honest Refusal", refusal_answer),
    ]:
        print(f"\n=== {label} ===")
        report = verifier.verify(sample)
        print(format_verification_report(report))
