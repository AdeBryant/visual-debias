import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from visual_debias.spair import validation_ids, pair_annotation, grid_centers, nearest_grid_ids, portable_annotation_name


class TestSPairHelpers(unittest.TestCase):
    def test_fixture_is_validation_only_and_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Layout/large").mkdir(parents=True)
            (root / "PairAnnotation/val").mkdir(parents=True)
            ids = ["0-a-b:cat", "1-c-d:cat", "2-e-f:dog"]
            (root / "Layout/large/val.txt").write_text("\n".join(ids))
            (root / "Layout/large/test.txt").write_text("9-z-z:cat")
            selection = validation_ids(root, per_category=1)
            self.assertEqual(len(selection), 2)
            self.assertEqual(selection, validation_ids(root, per_category=1))
            self.assertTrue(set(selection) <= set(ids))
            pair = ids[0]
            ann = {"category": "cat", "src_kps": [[0, 1]], "trg_kps": [[1, 2]], "trg_bndbox": [0, 0, 10, 5]}
            (root / "PairAnnotation/val" / portable_annotation_name(pair)).write_text(json.dumps(ann))
            self.assertNotIn(":", portable_annotation_name(pair))
            self.assertIn("%3A", portable_annotation_name(pair))
            cat, paths, src, dst, scale = pair_annotation(root, pair)
            self.assertEqual(cat, "cat")
            self.assertEqual(paths[0], root / "JPEGImages/cat/a.jpg")
            self.assertEqual(scale, 10.)
            np.testing.assert_array_equal(dst, [[1, 2]])

    def test_patch_centers_nonsquare(self):
        xy = grid_centers((40, 20), (2, 4))
        np.testing.assert_allclose(xy[[0, -1]], [[4.5, 4.5], [34.5, 14.5]])
        np.testing.assert_array_equal(nearest_grid_ids(xy[[0, -1]], xy), [0, 7])


if __name__ == "__main__":
    unittest.main()
