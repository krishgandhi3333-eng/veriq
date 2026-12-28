import unittest

import pandas as pd

from veriq import explain, fusion


def table(face_px, n=10):
    return pd.DataFrame({"face_found": [True] * n, "face_px": [face_px] * n, "sharpness": [100.0] * n})


class ExplainTests(unittest.TestCase):
    def test_tiny_video_is_flagged(self):
        meta = {"resolution": "124 x 152", "duration_sec": 9.9, "filename": "a.mp4"}
        text = " ".join(explain.quality_warnings(meta, table(90)))
        self.assertIn("Low resolution", text)
        self.assertIn("Small face", text)

    def test_good_video_has_no_warnings(self):
        meta = {"resolution": "1280 x 720", "duration_sec": 9, "filename": "a.mp4"}
        self.assertEqual(explain.quality_warnings(meta, table(300)), [])

    def test_no_verdict_claims_real_or_fake(self):
        empty = pd.DataFrame()
        for verdict in (fusion.NO_SIGNAL, fusion.INCONCLUSIVE):
            meaning, action = explain.summary(verdict, empty)
            self.assertIn("not", meaning)
            self.assertTrue(action)


if __name__ == "__main__":
    unittest.main()
