import unittest
from unittest.mock import patch

from panne import search


class SearchTests(unittest.TestCase):
    @patch("panne.requests.post")
    def test_semantic_ranking_and_cache(self, post):
        vectors = {"कब": [1, 0], "fee": [1, 10], "date": [2, 0]}
        def respond(url, headers, json, **kwargs):
            from unittest.mock import Mock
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
