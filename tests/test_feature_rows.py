import tempfile
import unittest
from pathlib import Path
import numpy as np
from visual_debias import FeatureRowBatch, open_feature_array, SpatialPQCodec, write_raw_features


class FeatureRowsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        rng = np.random.default_rng(2026)
        self.values = rng.normal(size=(7, 11, 24)).astype(np.float32)
        self.values[2, 3] = 0
        self.valid = rng.random((7,11)) > .5
        self.valid[2,3] = True

    def tearDown(self):
        self.tmp.cleanup()

    def assert_batches(self, source, mask):
        expected = source[:][mask]
        coords = np.argwhere(mask)
        for limit in (1, 5, 11, 25, 100, np.int64(3)):
            batches = list(source.iter_rows(chunk_rows=limit))
            self.assertTrue(all(isinstance(b, FeatureRowBatch) and 0 < len(b.values) <= limit for b in batches))
            np.testing.assert_array_equal(np.concatenate([b.coordinates for b in batches]), coords)
            np.testing.assert_allclose(np.concatenate([b.values for b in batches]), expected, rtol=1e-6, atol=1e-7)
        for bad in (-1, 0, True, np.bool_(False), 2.5):
            with self.assertRaises(ValueError):
                list(source.iter_rows(chunk_rows=bad))

    def test_raw_dense_sparse_and_valid_zero(self):
        for bits in (4, 8):
            for sparse in (True, False):
                p = self.path / f"raw{bits}{sparse}"
                mask = self.valid if sparse else np.ones(self.valid.shape, dtype=bool)
                write_raw_features(p, self.values, valid=mask if sparse else None, bits=bits)
                with open_feature_array(p) as src:
                    self.assertEqual(src.representation, "lossy raw features")
                    self.assert_batches(src, mask)
                    vals = list(src.iter_rows(chunk_rows=5))
                    zero = [b.values[(b.coordinates == (2, 3)).all(1)] for b in vals]
                    np.testing.assert_array_equal(np.concatenate(zero), np.zeros((1,24)))
                    # Explicit raw amplitude, not an implicit cosine normalization.
                    self.assertGreater(np.max(np.linalg.norm(np.concatenate([b.values for b in vals]), axis=1)), 2)
                with self.assertRaises(ValueError):
                    next(src.iter_rows())

    def test_normalized(self):
        codec = SpatialPQCodec.fit([self.values + .001], rank=16, block_size=3, centroids=16, iterations=2)
        p = self.path / "normalized"
        with codec.encode(self.values + .001, p): pass
        with open_feature_array(p) as src:
            self.assertEqual(src.representation, "lossy unit-normalized features")
            self.assert_batches(src, np.ones(self.valid.shape, dtype=bool))
            saved = next(src.iter_rows(chunk_rows=5))
        self.assertEqual(saved.values.shape, (5,24))
        with self.assertRaises(ValueError):
            next(src.iter_rows())


if __name__ == "__main__":
    unittest.main()

