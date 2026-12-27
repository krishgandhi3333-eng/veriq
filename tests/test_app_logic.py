"""Rules, video handling and report tests. These need no model weights."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from veriq import fusion, media, temporal
from veriq.pipeline import smooth_boxes


def table_for(scores, face=True):
    n = len(scores)
    return pd.DataFrame({"frame_index": range(n), "time_sec": np.arange(n) / 8,
                         "face_found": [face] * n, "score": scores if face else [np.nan] * n,
                         "face_px": [200] * n, "sharpness": [100.0] * n})


def assess(scores, face=True, summary=None):
    features = [np.ones(4) if face else None] * len(scores)
    table, _ = temporal.analyse_temporal(table_for(scores, face), features)
    return fusion.assess(table, temporal.suspicious_intervals(table), summary)[0]


class LogicTests(unittest.TestCase):
    def test_three_outcomes(self):
        self.assertEqual(assess([0.9] * 20), fusion.SUSPICIOUS)
        self.assertEqual(assess([0.1] * 20), fusion.NO_SIGNAL)
        self.assertEqual(assess([0.1] * 20, face=False), fusion.INCONCLUSIVE)
        self.assertEqual(assess([0.9] * 4), fusion.INCONCLUSIVE)

    def test_single_spike_is_not_suspicious(self):
        self.assertEqual(assess([0.1] * 10 + [0.99] + [0.1] * 10), fusion.NO_SIGNAL)

    def test_unstable_under_stress_is_inconclusive(self):
        summary = pd.DataFrame({"transformation": ["Gaussian blur"], "agreement": [0.3]})
        self.assertEqual(assess([0.9] * 20, summary=summary), fusion.INCONCLUSIVE)

    def test_interval_needs_raw_support(self):
        self.assertEqual(assess([0.55, 0.55, 0.1, 0.55, 0.55, 0.1] * 3), fusion.INCONCLUSIVE)

    def test_box_smoothing(self):
        boxes = [(10, 10, 100, 100), (12, 10, 103, 103), (10, 10, 100, 100), None, (400, 300, 90, 90)]
        out = smooth_boxes(boxes)
        self.assertEqual(out[1], (10, 10, 100, 100))
        self.assertIsNone(out[3])
        self.assertEqual(out[4], (400, 300, 90, 90))

    def test_corrupted_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.mp4"
            bad.write_bytes(b"not a video")
            with self.assertRaises(ValueError):
                media.video_info(bad)


if __name__ == "__main__":
    unittest.main()
