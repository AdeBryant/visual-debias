import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from scripts.prepare_spair_val import prepare
from visual_debias.spair import pair_annotation, validation_ids


class TestPrepareSpair(unittest.TestCase):
    def test_extract_validation_only_portable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "fixture.tar.gz"
            pair = "001-a-b:cat"
            ann = {"category": "cat", "src_imname": "a.jpg", "trg_imname": "b.jpg",
                   "src_kps": [[2, 3]], "trg_kps": [[4, 3]], "trg_bndbox": [0, 0, 10, 8]}
            items = {"PairAnnotation/trn/ignored.json": b"bad",
                     "PairAnnotation/test/ignored.json": b"bad",
                     "PairAnnotation/val/"+pair+".json": json.dumps(ann).encode(),
                     "JPEGImages/cat/a.jpg": b"mock a", "JPEGImages/cat/b.jpg": b"mock b",
                     "JPEGImages/dog/z.jpg": b"unneeded",
                     "Layout/large/test.txt": b"never use", "Layout/large/val.txt": pair.encode()}
            with tarfile.open(archive, "w:gz") as tar:
                for name, contents in items.items():
                    info = tarfile.TarInfo("SPair-71k/"+name)
                    info.size = len(contents)
                    tar.addfile(info, io.BytesIO(contents))
            val = root / "portable"
            result = prepare(archive, val, expected_size=archive.stat().st_size, expected_count=1)
            self.assertEqual(result["images"], 2)
            self.assertEqual(validation_ids(val), [pair])
            self.assertEqual(pair_annotation(val,pair)[1][0].read_bytes(), b"mock a")
            self.assertFalse((val/"PairAnnotation/trn").exists())
            self.assertFalse((val/"Layout/large/test.txt").exists())
            self.assertFalse((val/"JPEGImages/dog").exists())
            self.assertTrue((val/"PREPARED.json").is_file())
            with self.assertRaises(FileExistsError):
                prepare(archive, val, expected_size=archive.stat().st_size, expected_count=1)
