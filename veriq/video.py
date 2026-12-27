"""Read a video and sample frames together with their timestamps."""
import math

import cv2


def sample_frames(path, target_fps=8.0, max_frames=240):
    """Yield (frame_index, time_in_seconds, bgr_image).

    Frames are read in order (no seeking), so timestamps stay accurate for
    constant-frame-rate videos. Long videos are sampled more sparsely so that
    the whole video is covered with at most max_frames frames.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or math.isnan(fps) or fps <= 0:
            raise ValueError("Video has no readable frame rate, so timestamps cannot be computed.")

        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        step = max(1.0, fps / target_fps)
        if total > 0:
            step = max(step, total / max_frames)

        index, next_pick, count = 0, 0.0, 0
        while count < max_frames:
            if not cap.grab():
                break
            if index >= next_pick:
                ok, frame = cap.retrieve()
                if ok:
                    yield index, index / fps, frame
                    count += 1
                next_pick += step
            index += 1
    finally:
        cap.release()
