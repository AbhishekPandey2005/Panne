import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from lab import document_vectors, leaderboard, odd_scores, top_three


class LabTests(unittest.TestCase):
    def test_pairs_exclude_self_and_duplicates(self):
        vectors = np.array([[1, 0], [0, 1], [.8, .6], [-1, 0]])
        _, pairs = leaderboard(vectors)
        self.assertEqual(len(pairs), 6)
        self.assertEqual(pairs[0], (.8, 0, 2))
        scores = odd_scores(vectors)
        self.assertEqual(np.argmin(scores), 3)
        self.assertAlmostEqual(scores[3], -1.8 / 3)

    def test_restart_reuses_only_matching_document(self):
        texts = ["alpha", "beta", "gamma", "delta"]
        vectors = np.array([[0, 1], [-1, 0], [1, 0], [.8, .6]])
        with TemporaryDirectory() as folder:
            path = Path(folder)
            document_vectors(texts, "test", dict(zip(texts, vectors)), path)
            with patch("lab.prepare", side_effect=AssertionError("unexpected request")):
                saved, reused = document_vectors(texts, "test", {}, path)
            self.assertTrue(reused)
            self.assertEqual([i for i, _ in top_three(saved, np.array([1, 0]))], [2, 3, 0])
            reordered, reused = document_vectors(texts[::-1], "test", dict(zip(texts, vectors)), path)
            self.assertFalse(reused)
            np.testing.assert_array_equal(reordered, vectors[::-1])
