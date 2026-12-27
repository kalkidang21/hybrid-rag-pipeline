"""Offline unit tests covering Steps 5-8: semantic helpers, RRF, generator helpers, and verifier."""

import json
from pathlib import Path
import tempfile
import unittest

from src.chunker import Chunk
from src.generator import (
    CitedAnswer,
    build_context,
    build_prompt,
    extract_cited_indices,
    format_sources_legend,
)
from src.hybrid_search import SearchResult, reciprocal_rank_fusion
from src.semantic_search import (
    EMBEDDING_MODEL,
    SemanticSearcher,
    cosine_similarity,
    hash_text,
)
from src.verifier import (
    CitationVerifier,
    extract_numbers_and_codes,
    format_verification_report,
    is_refusal_answer,
    split_into_claims,
)


def make_chunk(chunk_id: str, source: str, section: str, body: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        source=source,
        section=section,
        text=f"[{source} | {section}]\n{body}",
    )


class TestSemanticHelpers(unittest.TestCase):
    def test_hash_text_is_deterministic_and_detects_edits(self) -> None:
        h1 = hash_text("Working from abroad: 30 days")
        h2 = hash_text("Working from abroad: 30 days")
        h3 = hash_text("Working from abroad: 45 days")

        self.assertEqual(len(h1), 64)
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)

    def test_cosine_similarity_handles_identical_orthogonal_opposite_and_zero(self) -> None:
        self.assertAlmostEqual(cosine_similarity([3.0, 4.0], [6.0, 8.0]), 1.0, places=6)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=6)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0, places=6)
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 2.0]), 0.0)

    def test_disk_cache_validates_model_and_survives_corrupt_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "index.json"
            searcher = SemanticSearcher.__new__(SemanticSearcher)
            searcher.cache_path = cache_file

            # 1. Missing file returns empty dict
            self.assertEqual(searcher._load_cache(), {})

            # 2. Matching model returns stored vectors
            cache_file.write_text(
                json.dumps({"model": EMBEDDING_MODEL, "vectors": {"abc": [0.1, 0.2]}}),
                encoding="utf-8",
            )
            self.assertEqual(searcher._load_cache(), {"abc": [0.1, 0.2]})

            # 3. Mismatched model invalidates cache
            cache_file.write_text(
                json.dumps({"model": "old-embedding-model", "vectors": {"abc": [0.1, 0.2]}}),
                encoding="utf-8",
            )
            self.assertEqual(searcher._load_cache(), {})

            # 4. Corrupt JSON falls back cleanly without crashing
            cache_file.write_text("{corrupt json", encoding="utf-8")
            self.assertEqual(searcher._load_cache(), {})


class TestReciprocalRankFusion(unittest.TestCase):
    def setUp(self) -> None:
        self.card_a = make_chunk("doc#1", "expense.md", "EXP-204", "Client dinners $110.")
        self.card_b = make_chunk("doc#2", "expense.md", "EXP-101", "Business travel.")
        self.card_c = make_chunk("doc#3", "remote.md", "Abroad", "30 calendar days.")

    def test_rrf_boosts_consensus_card_and_deduplicates_by_chunk_id(self) -> None:
        keyword_hits = [(self.card_a, 8.04), (self.card_b, 3.59)]
        semantic_hits = [(self.card_a, 0.88), (self.card_c, 0.79)]

        fused = reciprocal_rank_fusion(keyword_hits, semantic_hits, k=60)

        self.assertEqual(len(fused), 3)
        self.assertEqual(fused[0].card.chunk_id, "doc#1")
        self.assertEqual(fused[0].keyword_rank, 1)
        self.assertEqual(fused[0].semantic_rank, 1)
        self.assertAlmostEqual(fused[0].rrf_score, (1.0 / 61) + (1.0 / 61), places=6)

        # Single-searcher cards still survive with None for the other rank
        by_id = {res.card.chunk_id: res for res in fused}
        self.assertEqual(by_id["doc#2"].keyword_rank, 2)
        self.assertIsNone(by_id["doc#2"].semantic_rank)
        self.assertIsNone(by_id["doc#3"].keyword_rank)
        self.assertEqual(by_id["doc#3"].semantic_rank, 2)

    def test_rrf_respects_custom_weights(self) -> None:
        keyword_hits = [(self.card_b, 12.0)]
        semantic_hits = [(self.card_c, 0.85)]

        fused = reciprocal_rank_fusion(
            keyword_hits,
            semantic_hits,
            k=60,
            keyword_weight=0.0,
            semantic_weight=1.0,
        )

        self.assertEqual(fused[0].card.chunk_id, "doc#3")
        self.assertGreater(fused[0].rrf_score, fused[1].rrf_score)


class TestGeneratorHelpers(unittest.TestCase):
    def setUp(self) -> None:
        self.results = [
            SearchResult(
                card=make_chunk("r#1", "remote_work_policy.md", "Working From Abroad", "30 days via HR-INTL-09."),
                rrf_score=0.032,
            ),
            SearchResult(
                card=make_chunk("e#1", "expense_reimbursement.md", "EXP-101", "Hotel cap $375 in Tokyo."),
                rrf_score=0.016,
            ),
        ]

    def test_build_context_and_prompt_number_cards_from_one(self) -> None:
        context = build_context(self.results)
        self.assertIn("[1] Source: remote_work_policy.md | Section: Working From Abroad", context)
        self.assertIn("[2] Source: expense_reimbursement.md | Section: EXP-101", context)
        self.assertIn("\n\n---\n\n", context)

        prompt = build_prompt("Can I work from Japan?", self.results)
        self.assertIn("Question: Can I work from Japan?", prompt)
        self.assertIn("Answer (with inline citations like [1]):", prompt)

    def test_extract_cited_indices_preserves_order_and_deduplicates(self) -> None:
        self.assertEqual(extract_cited_indices("Rule A [2]. Rule B [1][2]."), [2, 1])
        self.assertEqual(extract_cited_indices("No citations here."), [])

    def test_format_sources_legend_handles_valid_invalid_and_empty(self) -> None:
        cited = CitedAnswer(
            question="Q",
            answer="A [1][9]",
            sources=self.results,
            cited_indices=[1, 9],
        )
        legend = format_sources_legend(cited)
        self.assertIn("[1] remote_work_policy.md | Working From Abroad", legend)
        self.assertIn("[9] (WARNING: invalid citation index!)", legend)

        empty_cited = CitedAnswer(question="Q", answer="Refusal", sources=self.results, cited_indices=[])
        self.assertEqual(format_sources_legend(empty_cited), "  (No sources cited)")


class TestCitationVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.meals_card = make_chunk(
            "exp#4",
            "expense_reimbursement.md",
            "EXP-204: Client & Team Meals",
            "Individual travel meals are capped at $85 per day. Client dinners have a soft cap of $110 per person.",
        )
        self.learning_card = make_chunk(
            "exp#5",
            "expense_reimbursement.md",
            "EXP-310: Learning & Development Budget",
            "Every full-time employee receives $1,500 per calendar year. Purchases under $300 are auto-approved.",
        )
        self.sources = [
            SearchResult(card=self.meals_card, rrf_score=0.032),
            SearchResult(card=self.learning_card, rrf_score=0.016),
        ]
        self.verifier = CitationVerifier()

    def test_honest_refusal_passes_without_citations(self) -> None:
        answer = "I couldn't find that information in the provided company documents."
        self.assertTrue(is_refusal_answer(answer))

        cited = CitedAnswer(question="Pets?", answer=answer, sources=self.sources, cited_indices=[])
        report = self.verifier.verify(cited)

        self.assertTrue(report.passed)
        self.assertTrue(report.is_refusal)
        self.assertEqual(report.grounded_ratio, 1.0)
        self.assertIn("honest refusal", format_verification_report(report))

    def test_extract_numbers_and_codes_ignores_citation_brackets(self) -> None:
        sentence = "Under EXP-310, staff get $1,500 per year (auto-approved under $300) [1][2]."
        self.assertEqual(extract_numbers_and_codes(sentence), ["exp-310", "$1,500", "$300"])

    def test_split_into_claims_strips_bullets_and_short_fragments(self) -> None:
        text = "- Meals are capped at $85 per day [1].\n- Yes.\n* Dinners are capped at $110 per person [1]."
        claims = split_into_claims(text)
        self.assertEqual(len(claims), 2)
        self.assertTrue(claims[0].startswith("Meals are capped"))
        self.assertTrue(claims[1].startswith("Dinners are capped"))

    def test_verifier_passes_grounded_and_multi_card_citations(self) -> None:
        cited = CitedAnswer(
            question="What are meal and learning limits?",
            answer=(
                "Under EXP-204, individual travel meals are capped at $85 per day [1]. "
                "Learning budget is $1500 per year under EXP-310 [2]. "
                "Both $110 client dinners and $300 auto-approvals apply [1][2]."
            ),
            sources=self.sources,
            cited_indices=[1, 2],
        )
        report = self.verifier.verify(cited)

        self.assertTrue(report.passed)
        self.assertFalse(report.is_refusal)
        self.assertEqual(report.grounded_ratio, 1.0)
        self.assertEqual(report.warnings, [])

    def test_verifier_flags_invalid_index_missing_citation_and_wrong_number(self) -> None:
        cited = CitedAnswer(
            question="Dinner limit?",
            answer=(
                "Client dinners have a cap of $500 per person [1]. "
                "Free wine is always covered by Finance. "
                "Team offsites happen every Friday [9]."
            ),
            sources=[self.sources[0]],
            cited_indices=[1, 9],
        )
        report = self.verifier.verify(cited)

        self.assertFalse(report.passed)
        self.assertEqual(report.grounded_ratio, 0.0)
        self.assertEqual(len(report.warnings), 3)
        self.assertTrue(any("$500" in w for w in report.warnings))
        self.assertTrue(any("Missing citation" in w for w in report.warnings))
        self.assertTrue(any("Invalid citation index: [9]" in w for w in report.warnings))

    def test_verifier_flags_answer_with_no_verifiable_claims(self) -> None:
        cited = CitedAnswer(question="Q", answer="Yes.", sources=self.sources, cited_indices=[])
        report = self.verifier.verify(cited)

        self.assertFalse(report.passed)
        self.assertEqual(report.grounded_ratio, 0.0)
        self.assertEqual(report.warnings, ["Answer contained no verifiable claims."])


if __name__ == "__main__":
    unittest.main()
