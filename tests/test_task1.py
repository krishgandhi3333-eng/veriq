"""Run from the project folder:  python -m unittest discover tests -v"""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from extract_faces import extract
from veriq.faces import crop_face
from veriq.video import sample_frames


def make_video(path, frames=50, fps=25):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for _ in range(frames):
        writer.write(np.zeros((240, 320, 3), np.uint8))
    writer.release()


class Task1Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.video = self.dir / "blank.mp4"
        make_video(self.video)

    def tearDown(self):
        self.tmp.cleanup()

    def test_timestamps(self):
        times = [t for _, t, _ in sample_frames(self.video, target_fps=5)]
        self.assertEqual(len(times), 10)  # 2 s of video at 5 fps
        self.assertAlmostEqual(times[1], 0.2)

    def test_cap_still_covers_whole_video(self):
        times = [t for _, t, _ in sample_frames(self.video, target_fps=25, max_frames=10)]
        self.assertEqual(len(times), 10)
        self.assertGreater(times[-1], 1.7)

    def test_crop_at_image_edge(self):
        crop = crop_face(np.zeros((100, 100, 3), np.uint8), (0, 0, 80, 80))
        self.assertEqual(crop.shape, (256, 256, 3))

    def test_no_face_is_reported_honestly(self):
        self.assertEqual(extract(self.video, self.dir / "out", target_fps=5), (10, 0))

    def test_bad_file(self):
        with self.assertRaises(ValueError):
            list(sample_frames(self.dir / "missing.mp4"))


if __name__ == "__main__":
    unittest.main()
