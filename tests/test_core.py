import unittest
import numpy as np
from visual_debias import fit_blank_basis, remove_subspace, evaluate_ranked_matches
from visual_debias.demo import run


class TestProjection(unittest.TestCase):
    def setUp(self):
        self.blank = np.c_[np.eye(4), np.zeros((4, 2))]
        self.basis = fit_blank_basis(self.blank, 3)

    def test_reject_full_and_excess_rank(self):
        for rank in (0, 6, 500, 4):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                fit_blank_basis(self.blank, rank)

    def test_projection_orthogonal_and_unit(self):
        x = np.random.default_rng(23).normal(size=(3, 5, 6))
        y, norm = remove_subspace(x, self.basis)
        np.testing.assert_allclose(y @ self.basis.vectors, 0., atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(y, axis=-1), 1.)
        self.assertTrue(np.all(norm > 0.))

    def test_collapse_caught_before_normalization(self):
        x = self.basis.vectors.T
        with self.assertRaises(ValueError):
            remove_subspace(x, self.basis)

    def test_zero_strength_raw(self):
        x = np.random.default_rng(1).normal(size=(8, 6))
        y, norm = remove_subspace(x, self.basis, 0.)
        np.testing.assert_allclose(y, x / np.linalg.norm(x, axis=-1, keepdims=True))
        np.testing.assert_allclose(norm, 1.)

    def test_nonfinite_or_invalid_strength_rejected(self):
        x = np.ones((1, 6))
        for strength in (np.nan, -1., 1.1):
            with self.assertRaises(ValueError):
                remove_subspace(x, self.basis, strength)


class TestMatching(unittest.TestCase):
    def test_rank_and_trap_denominator(self):
        target = np.eye(3)
        xy = np.c_[np.arange(3), np.zeros(3)]
        q = np.array([[1., .8, 0.], [0., 1., 0.]])
        r = evaluate_ranked_matches(q, target, xy, xy[[1, 1]], .01,
                                   source_xy=xy[[0, 1]], trap_radius=.01, k=2)
        self.assertEqual(r["top1"], .5)
        self.assertEqual(r["topk"], 1.)
        self.assertEqual(r["trap_eligible"], 1)
        self.assertEqual(r["trap_rate"], 1.)
        self.assertEqual(r["grid_oracle"], 1.)

    def test_synthetic_demo(self):
        r = run()
        self.assertEqual(r["evidence"], "synthetic_only")
        self.assertEqual(r["results"]["0.0"]["top1"], 0.)
        self.assertEqual(r["results"]["1.0"]["top1"], 1.)
        self.assertEqual(r["results"]["1.0"]["trap_rate"], 0.)


if __name__ == "__main__":
    unittest.main()
