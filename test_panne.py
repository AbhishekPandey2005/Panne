import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from panne import answer_span, extract, page_text, search


class ExtractionTests(unittest.TestCase):
    def test_columns_and_kerning(self):
        # Synthetic PDF with horizontally scaled text and a kerned word.
        passages, skipped = extract(Path(__file__).with_name("test_columns.pdf").read_bytes())
        self.assertEqual(skipped, 0)
        page, contact = search(passages, "email")[0]
        self.assertEqual(page, 1)
        self.assertRegex(contact, r"PERSON\s+Email:demo@example.test")
        self.assertIn("\nPortfolio", contact)
        education = search(passages, "Technology")[0][1]
        self.assertRegex(education, r"Institute of Technology\s+Example City")

    def test_ignore_layout_that_loses_or_reorders_text(self):
        page = Mock()
        for layout in ["First", "Second First"]:
            page.extract_text.return_value = layout
            self.assertEqual(page_text(page, "First Second"), "First Second")


class SearchTests(unittest.TestCase):
    def test_highlight_keeps_row_and_decimal(self):
        passage = "Results\nFirst: 9.50 points\nSecond: 8.75 points"
        start, end = answer_span(passage, "second")
        self.assertEqual(passage[start:end], "Second: 8.75 points")

    def test_highlight_uses_indic_sentence_boundaries(self):
        passage = "प्रवेश निःशुल्क है। परीक्षा सोमवार को है। परिणाम जून में आएगा।"
        start, end = answer_span(passage, "परीक्षा कब है?")
        self.assertEqual(passage[start:end], "परीक्षा सोमवार को है।")

    @patch("panne.requests.post")
    def test_cross_language_highlight_reuses_query(self, post):
        question = "परीक्षा कब है?"
        passage = "The fee is waived. Exams start on Monday."
        vectors = {question: [1, 0], passage: [1, 0],
                   "The fee is waived.": [0, 1], "Exams start on Monday.": [1, 0]}

        def respond(*args, **kwargs):
            response = Mock(status_code=200)
            vector = vectors[kwargs["json"]["input"]]
            response.json.return_value = {"data": [{"embedding": vector}]}
            return response

        post.side_effect = respond
        cache = {}
        hits = search([(1, passage)], question, "dummy", cache)
        for _ in range(2):
            a, b = answer_span(hits[0][1], question, "dummy", cache)
            self.assertEqual(passage[a:b], "Exams start on Monday.")
        self.assertEqual(post.call_count, 4)

    @patch("panne.requests.post")
    def test_semantic_ranking_and_cache(self, post):
        vectors = {"कब": [1, 0], "fee": [1, 10], "date": [2, 0]}
        def respond(url, headers, json, **kwargs):
            response = Mock(status_code=200)
            response.json.return_value = {"data": [{"embedding": vectors[json["input"]]}]}
            return response
        post.side_effect = respond
        cache = {}
        for _ in range(2):
            self.assertEqual(search([(1, "fee"), (2, "date")], "कब", "dummy", cache),
                             [(2, "date")])
        self.assertEqual(post.call_count, 3)

    def test_keyword(self):
        pages = [(1, "परीक्षा की तारीख"), (2, "शुल्क")]
        self.assertEqual(search(pages, "परीक्षा"), pages[:1])
        self.assertFalse(search(pages, "weather"))

    def test_contest_questions(self):
        pages = [(1, "Prizes\nWinner receives ₹5,000."),
                 (2, "Judging criteria\nDesign and usability count equally."),
                 (3, "Prize money\nPrize payments are made by bank transfer.")]
        self.assertEqual(search(pages, "What are the winning rules?")[0], pages[1])
        self.assertEqual(search(pages, "What is the first prize?")[0], pages[0])
