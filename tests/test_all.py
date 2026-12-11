import unittest

import numpy as np
import torch

from selfcheck import scores as S
from selfcheck import stats as T
from selfcheck.tta import TRANSFORMS, apply, invert


class TestTTA(unittest.TestCase):
    def test_eight_distinct_transforms_and_identity_first(self):
        x = torch.arange(16.0).reshape(1, 1, 4, 4)
        outs = [apply(x, k, f) for k, f in TRANSFORMS]
        self.assertTrue(torch.equal(outs[0], x))
        self.assertEqual(len({tuple(o.flatten().tolist()) for o in outs}), 8)

    def test_invert_undoes_apply(self):
        x = torch.rand(2, 3, 6, 6, generator=torch.Generator().manual_seed(0))
        for k, f in TRANSFORMS:
            self.assertTrue(torch.equal(invert(apply(x, k, f), k, f), x))

    def test_known_rotation(self):
        x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.assertEqual(apply(x, 1, False).tolist(), [[2.0, 4.0], [1.0, 3.0]])   # one quarter-turn anticlockwise
        self.assertEqual(apply(x, 0, True).tolist(), [[2.0, 1.0], [4.0, 3.0]])


class TestScores(unittest.TestCase):
    def setUp(self):
        self.prob = np.array([[[0.9, 0.9], [0.1, 0.1]], [[0.5, 0.5], [0.5, 0.5]], [[0.0, 0.0], [0.0, 0.0]]])
        self.mask = self.prob > 0.5

    def test_predicted_area(self):
        np.testing.assert_allclose(S.predicted_area(self.mask), [0.5, 0.0, 0.0])

    def test_mean_confidence(self):
        np.testing.assert_allclose(S.mean_confidence(self.prob), [0.9, 0.5, 1.0])

    def test_foreground_confidence_and_empty_prediction(self):
        np.testing.assert_allclose(S.foreground_confidence(self.prob, self.mask), [0.9, 0.0, 0.0])

    def test_negative_entropy_known_values(self):
        h = -(0.9 * np.log2(0.9) + 0.1 * np.log2(0.1))
        np.testing.assert_allclose(S.negative_entropy(self.prob), [-h, -1.0, 0.0], atol=1e-9)

    def test_agreement(self):
        a = np.array([[[True, True], [False, False]]])
        same, half, none = a.copy(), np.array([[[True, False], [False, False]]]), ~a
        np.testing.assert_allclose(S.agreement(a, np.stack([same])), [1.0])
        np.testing.assert_allclose(S.agreement(a, np.stack([half])), [2 / 3])      # 2*1 / (2+1)
        np.testing.assert_allclose(S.agreement(a, np.stack([same, none])), [0.5])
        empty = np.zeros_like(a)
        np.testing.assert_allclose(S.agreement(empty, np.stack([empty])), [1.0])

    def test_shape_mismatch_fails(self):
        with self.assertRaises(AssertionError):
            S.agreement(self.mask, self.mask)


class TestStats(unittest.TestCase):
    def test_auroc_perfect_inverted_and_ties(self):
        fail = np.array([True, True, False, False])
        self.assertEqual(T.auroc_low_score_detects_failure(np.array([0.1, 0.2, 0.8, 0.9]), fail), 1.0)
        self.assertEqual(T.auroc_low_score_detects_failure(np.array([0.8, 0.9, 0.1, 0.2]), fail), 0.0)
        self.assertEqual(T.auroc_low_score_detects_failure(np.ones(4), fail), 0.5)
        self.assertEqual(T.auroc_low_score_detects_failure(np.array([0.1, 0.9, 0.5, 0.95]), fail), 0.75)   # 3 of 4 pairs ordered

    def test_auroc_matches_pair_counting(self):
        rng = np.random.default_rng(0)
        s, f = rng.integers(0, 5, 60).astype(float), rng.random(60) < 0.3
        pairs = [(a < b) + 0.5 * (a == b) for a in s[f] for b in s[~f]]
        self.assertAlmostEqual(T.auroc_low_score_detects_failure(s, f), float(np.mean(pairs)), places=12)

    def test_auroc_needs_both_classes(self):
        with self.assertRaises(AssertionError):
            T.auroc_low_score_detects_failure(np.arange(3.0), np.zeros(3, dtype=bool))

    def test_spearman_monotone(self):
        x = np.arange(10.0)
        self.assertAlmostEqual(T.spearman(x, x ** 3), 1.0)
        self.assertAlmostEqual(T.spearman(x, -x), -1.0)

    def test_cutoff_and_operating_point(self):
        val = np.arange(1, 11) / 10                         # 0.1 .. 1.0
        cut = T.flag_cutoff(val, 0.2)
        self.assertTrue(0.2 <= cut < 0.3)
        score = np.array([0.05, 0.25, 0.5, 0.6, 0.9])
        dice = np.array([0.1, 0.2, 0.9, 0.4, 0.8])
        op = T.operating_point(score, dice, dice < 0.5, cut)
        self.assertAlmostEqual(op["flagged_fraction"], 0.4)
        self.assertAlmostEqual(op["failures_caught"], 2 / 3)
        self.assertAlmostEqual(op["failure_rate_unflagged"], 1 / 3)
        self.assertAlmostEqual(op["mean_dice_unflagged"], 0.7)

    def test_risk_coverage_oracle_and_constant(self):
        dice = np.array([0.2, 0.4, 0.6, 0.8])
        f = np.array([0.0, 0.25, 0.5, 0.75])
        np.testing.assert_allclose(T.risk_coverage(dice, dice, f), [0.5, 0.6, 0.7, 0.8])
        np.testing.assert_allclose(T.risk_coverage(-dice, dice, f), [0.5, 0.4, 0.3, 0.2])   # worst possible score
        with self.assertRaises(AssertionError):
            T.risk_coverage(dice, dice, np.array([1.0]))

    def test_bootstrap_reproducible_and_brackets(self):
        v = np.random.default_rng(1).normal(0.7, 0.1, 200)
        fn = lambda idx: float(v[idx].mean())
        a = T.bootstrap_mean_over_models(fn, 200, 500, 0, 0.95)
        self.assertEqual(a, T.bootstrap_mean_over_models(fn, 200, 500, 0, 0.95))
        self.assertTrue(a[0] < v.mean() < a[1])


if __name__ == "__main__":
    unittest.main()
