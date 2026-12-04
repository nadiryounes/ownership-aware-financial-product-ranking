"""Portable Mission 02 historical-audit metric and paired-inference unit tests (11 tests)."""
from __future__ import annotations

import math
import unittest

import numpy as np

from digital_4739767_m02.metrics_independent import evaluate_one
from digital_4739767_m02.metrics_vectorized import (
    evaluate,
    reconcile,
    validate_alignment,
    validate_recommendations,
)
from digital_4739767_m02.paired_inference import holm, paired


class MetricTests(unittest.TestCase):
    def test_owned_relevant_product(self):
        t = np.array([[1, 1, 0]], bool)
        o = np.array([[1, 0, 0]], bool)
        c = reconcile(t, o)
        self.assertEqual(c.tolist(), [[False, True, False]])
        a = np.array([[1, 2, -1, -1, -1]])
        old = evaluate(a, t, [0, 1, 2])[0]
        new = evaluate(a, c, [0, 1, 2])[0]
        self.assertAlmostEqual(old[1], 0.5)
        self.assertAlmostEqual(new[1], 1.0)
        self.assertEqual(old[0], new[0])
        self.assertEqual(old[4], new[4])

    def test_multiple_removed(self):
        t = np.ones((1, 5), bool)
        o = np.array([[1, 0, 1, 0, 1]], bool)
        self.assertEqual(np.flatnonzero(reconcile(t, o)[0]).tolist(), [1, 3])

    def test_empty_corrected_truth(self):
        x = evaluate(np.array([[1, 2, -1, -1, -1]]), np.zeros((1, 3), bool), [0, 1, 1])[0]
        self.assertTrue(np.all(x[:6] == 0))
        self.assertEqual(x[6], 0.5)

    def test_short_list_denominators(self):
        x = evaluate_one([1], {1, 2}, [0, 1, 2])
        self.assertEqual(x[0], 0.2)
        self.assertEqual(x[1], 0.5)
        self.assertAlmostEqual(x[2], 1 / (1 + 1 / math.log2(3)))
        self.assertEqual(x[3], 0.5)

    def test_empty_list(self):
        self.assertEqual(evaluate_one([], {0}, [0]), (0, 0, 0, 0, 0, 0, 0))

    def test_duplicate_rejection(self):
        with self.assertRaises(ValueError):
            validate_recommendations(np.array([[1, 1, -1, -1, -1]]), 3)
        with self.assertRaises(ValueError):
            evaluate_one([1, 1], {1}, [0, 1])

    def test_alignment(self):
        validate_alignment([0, 2, 3], [0, 2, 3])
        with self.assertRaises(ValueError):
            validate_alignment([0, 2, 3], [0, 3, 2])
        with self.assertRaises(ValueError):
            validate_alignment([0, 0], [0, 0])

    def test_indices(self):
        for a in [[3, -1, -1, -1, -1], [-2, -1, -1, -1, -1], [1, -1, 2, -1, -1]]:
            with self.assertRaises(ValueError):
                validate_recommendations(np.array([a]), 3)

    def test_independent_random_cases_and_immutability(self):
        rng = np.random.default_rng(20261130)
        a = np.full((400, 5), -1, dtype=int)
        for i in range(len(a)):
            n = int(rng.integers(0, 6))
            a[i, :n] = rng.choice(9, n, replace=False)
        old = a.copy()
        truth = rng.random((400, 9)) < 0.35
        cats = [0, 0, 1, 1, 2, 2, 3, 3, 4]
        vector = evaluate(a, truth, cats)
        scalar = np.array([
            evaluate_one([int(v) for v in a[i] if v >= 0], set(np.flatnonzero(truth[i]).tolist()), cats)
            for i in range(len(a))
        ])
        np.testing.assert_allclose(vector, scalar, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(a, old)

    def test_holm_and_resolution(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06], rtol=0, atol=1e-15)
        result = paired(np.zeros(8), 42, bootstrap=20, permutations=99)
        self.assertEqual(result["raw_p"], 1)
        self.assertEqual(result["exceedance_count"], 99)
        self.assertEqual(result["p_denominator"], 100)

    def test_zero_relevance_no_age_rule(self):
        t = np.array([[1, 1]], bool)
        o = np.zeros_like(t)
        np.testing.assert_array_equal(reconcile(t, o), t)


if __name__ == "__main__":
    unittest.main(verbosity=2)
