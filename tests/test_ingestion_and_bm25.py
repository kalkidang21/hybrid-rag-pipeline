"""Offline unit tests covering Steps 1-4: loader, chunker, and BM25 keyword search."""

from pathlib import Path
import tempfile
import unittest

from src.chunker import chunk_documents, split_by_headings, split_long_section
from src.keyword_search import KeywordSearcher, split_into_words
from src.loader import load_documents

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


class TestDocumentLoader(unittest.TestCase):
    def test_loads_sample_docs_in_sorted_order(self) -> None:
        docs = load_documents(DOCS_DIR)
        sources = [doc.source for doc in docs]

        self.assertEqual(
            sources,
            [
                "expense_reimbursement.md",
                "incident_response_runbook.md",
                "onboarding_guide.md",
                "remote_work_policy.md",
            ],
        )
        for doc in docs:
            self.assertTrue(doc.content.strip())

    def test_ignores_unsupported_empty_files_and_subfolders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "b_note.txt").write_text("Second alphabetically.", encoding="utf-8")
            (root / "a_guide.MD").write_text("# Guide\nFirst alphabetically.", encoding="utf-8")
            (root / "empty.md").write_text("   \n\t  ", encoding="utf-8")
            (root / "diagram.png").write_bytes(b"\x89PNG\r\n")

            nested = root / "nested"
            nested.mkdir()
            (nested / "ignored.md").write_text("Inside subfolder.", encoding="utf-8")

            docs = load_documents(root)

            self.assertEqual([d.source for d in docs], ["a_guide.MD", "b_note.txt"])


class TestChunker(unittest.TestCase):
    def test_split_by_headings_skips_empty_sections_and_ignores_hashtags(self) -> None:
        sample = (
            "Intro paragraph before any heading.\n\n"
            "## 1. Channels\n"
            "Ask in #ask-it for help.\n\n"
            "## 2. Parent Heading Without Body\n\n"
            "### EXP-101: Travel\n"
            "Economy class is standard."
        )

        sections = split_by_headings(sample)

        self.assertEqual(
            sections,
            [
                ("Overview", "Intro paragraph before any heading."),
                ("1. Channels", "Ask in #ask-it for help."),
                ("EXP-101: Travel", "Economy class is standard."),
            ],
        )

    def test_split_long_section_keeps_short_text_intact(self) -> None:
        text = "Short policy rule."
        self.assertEqual(split_long_section(text, max_chars=750, overlap=120), [text])

    def test_split_long_section_splits_paragraphs_with_overlap(self) -> None:
        text = (
            "Submit all receipts within 30 days.\n\n"
            "Finance pays in 5 days.\n\n"
            "Paid via ACH."
        )

        pieces = split_long_section(text, max_chars=55, overlap=15)

        self.assertEqual(len(pieces), 2)
        self.assertEqual(pieces[0], "Submit all receipts within 30 days.")
        self.assertTrue(pieces[1].startswith("within 30 days.\n\n"))
        self.assertIn("Finance pays in 5 days.", pieces[1])
        self.assertIn("Paid via ACH.", pieces[1])

    def test_chunk_documents_creates_labeled_index_cards(self) -> None:
        docs = load_documents(DOCS_DIR)
        cards = chunk_documents(docs)

        self.assertEqual(len(cards), 20)
        for card in cards:
            self.assertTrue(card.chunk_id.startswith(f"{card.source}#card-"))
            self.assertTrue(card.text.startswith(f"[{card.source} | {card.section}]\n"))


class TestKeywordSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        docs = load_documents(DOCS_DIR)
        cls.cards = chunk_documents(docs)
        cls.searcher = KeywordSearcher(cls.cards)

    def test_split_into_words_preserves_codes_and_subtokens(self) -> None:
        tokens = split_into_words("How do I fix ERR_DB_POOL_99?")
        self.assertEqual(
            tokens,
            ["how", "do", "i", "fix", "err_db_pool_99", "err", "db", "pool", "99"],
        )

    def test_split_into_words_drops_single_char_subtokens(self) -> None:
        self.assertEqual(split_into_words("SEV-1"), ["sev-1", "sev"])

    def test_bm25_ranks_exact_error_code_first(self) -> None:
        hits = self.searcher.search("How do I fix ERR_DB_POOL_99?", top_k=2)
        self.assertTrue(hits)
        top_card, top_score = hits[0]
        self.assertEqual(top_card.source, "incident_response_runbook.md")
        self.assertIn("ERR_DB_POOL_99", top_card.section)
        self.assertGreater(top_score, 0.0)

    def test_bm25_ranks_exact_policy_code_first(self) -> None:
        hits = self.searcher.search("What is policy EXP-204?", top_k=2)
        self.assertTrue(hits)
        top_card, _ = hits[0]
        self.assertEqual(top_card.source, "expense_reimbursement.md")
        self.assertIn("EXP-204", top_card.section)

    def test_bm25_matches_subtoken_without_full_error_code(self) -> None:
        hits = self.searcher.search("connection pool exhausted", top_k=2)
        self.assertTrue(hits)
        top_card, _ = hits[0]
        self.assertIn("ERR_DB_POOL_99", top_card.section)

    def test_bm25_filters_zero_score_results(self) -> None:
        self.assertEqual(self.searcher.search("zzzz_unmatched_token_12345"), [])


if __name__ == "__main__":
    unittest.main()
