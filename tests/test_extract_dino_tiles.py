import unittest
from scripts.extract_dino_tiles import origins

class DinoTileAdapterTests(unittest.TestCase):
    def test_cover(self):
        self.assertEqual(origins(93,48,24),[0,24,45])
        self.assertEqual(origins(93,48,45),[0,45])
        self.assertEqual(origins(48,48,24),[0])
        with self.assertRaises(ValueError):origins(100,48,49)
