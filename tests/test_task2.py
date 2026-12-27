"""Checks that the real pretrained model runs. It does NOT measure accuracy."""
import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from download_weights import PATH as WEIGHTS
from score_faces import score
from veriq.spatial import load_model, predict


@unittest.skipUnless(WEIGHTS.exists(), "run download_weights.py first")
class Task2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.device = load_model(WEIGHTS)
        rng = np.random.default_rng(0)
        cls.noise = rng.integers(0, 256, (256, 256, 3), np.uint8)
        cls.gray = np.full((256, 256, 3), 128, np.uint8)

    def test_real_outputs(self):
        a, b = predict(self.model, self.device, [self.noise, self.gray])
        print(f"\n  model outputs: noise={a:.4f} gray={b:.4f}")
        self.assertTrue(0 <= a <= 1 and 0 <= b <= 1)
        self.assertNotAlmostEqual(a, b, places=4)  # output depends on the input
        self.assertAlmostEqual(a, predict(self.model, self.device, [self.noise])[0], places=4)

    def test_timestamps_kept_and_missing_faces_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cv2.imwrite(str(folder / "a.png"), self.noise)
            with open(folder / "manifest.csv", "w", newline="") as f:
                csv.writer(f).writerows([
                    ["frame_index", "time_sec", "face_found", "crop_file"],
                    [0, "0.000", 1, "a.png"],
                    [5, "0.200", 0, ""]])
            rows = score(folder, self.model, self.device)
        self.assertEqual([r["time_sec"] for r in rows], ["0.000", "0.200"])
        self.assertTrue(rows[0]["fake_probability"])
        self.assertFalse(rows[1].get("fake_probability"))


if __name__ == "__main__":
    unittest.main()
