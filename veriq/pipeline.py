"""Video -> face crops -> model scores and features."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from veriq.faces import crop_face, detect_largest_face
from veriq.spatial import predict_with_features
from veriq.video import sample_frames

DETECT_SIDE = 640  # detect faces on a smaller copy to save time


def find_face(frame):
    scale = min(1.0, DETECT_SIDE / max(frame.shape[:2]))
    small = frame if scale == 1 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    box = detect_largest_face(small)
    return None if box is None else tuple(int(round(v / scale)) for v in box)


def smooth_boxes(boxes, radius=2):
    """Median of neighbouring boxes to remove detector jitter.

    A missing face or a large jump (another person, a scene cut) ends the group.
    """
    def close(a, b):
        return abs(a[0] - b[0]) < a[2] * 0.3 and abs(a[1] - b[1]) < a[3] * 0.3 and 0.75 < b[2] / a[2] < 1.33

    result = []
    for i, box in enumerate(boxes):
        if box is None:
            result.append(None)
            continue
        group = [box]
        for step in (-1, 1):
            j = i + step
            while 0 <= j < len(boxes) and abs(j - i) <= radius and boxes[j] and close(box, boxes[j]):
                group.append(boxes[j])
                j += step
        result.append(tuple(int(v) for v in np.median(group, axis=0)))
    return result


def write_image(path, image):
    ok, data = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise RuntimeError(f"Could not save {path}")
    Path(path).write_bytes(data.tobytes())


def analyse(video_path, work_dir, model, device, max_frames=96, progress=lambda f, t: None):
    """Return (frames table, features list). Features are None where no face was found."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # Pass 1: find faces. Frames are not kept in memory.
    rows, boxes = [], []
    progress(0.05, "Finding faces")
    for n, (index, time_sec, frame) in enumerate(sample_frames(video_path, 8.0, max_frames)):
        boxes.append(find_face(frame))
        rows.append({"frame_index": index, "time_sec": round(time_sec, 3)})
        progress(0.05 + 0.35 * min(1, (n + 1) / max_frames), f"Finding faces: frame {n + 1}")
    if not rows:
        raise ValueError("No frames could be read from this video.")
    boxes = smooth_boxes(boxes)

    # Pass 2: crop, save evidence images and score in small batches.
    features = [None] * len(rows)
    pending = []

    def flush():
        if pending:
            scores, feats = predict_with_features(model, device, [c for _, c in pending])
            for (i, _), score, feat in zip(pending, scores, feats):
                rows[i]["score"] = float(score)
                features[i] = feat
            pending.clear()

    for i, (index, _, frame) in enumerate(sample_frames(video_path, 8.0, max_frames)):
        box = boxes[i]
        row = rows[i]
        row.update(face_found=box is not None, score=np.nan, face_px=np.nan,
                   sharpness=np.nan, crop_file="", box=box)
        preview = frame.copy()
        if box is not None:
            x, y, w, h = box
            crop = crop_face(frame, box)
            row["crop_file"] = f"crop_{index:06d}.png"
            row["face_px"] = w
            row["sharpness"] = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
            write_image(work_dir / row["crop_file"], crop)
            cv2.rectangle(preview, (x, y), (x + w, y + h), (255, 160, 40), max(2, w // 60))
            pending.append((i, crop))
        row["frame_file"] = f"frame_{index:06d}.jpg"
        shrink = min(1.0, 640 / preview.shape[1])
        write_image(work_dir / row["frame_file"], cv2.resize(preview, None, fx=shrink, fy=shrink))
        if len(pending) == 8:
            flush()
        progress(0.4 + 0.55 * (i + 1) / len(rows), f"Running the detector: frame {i + 1} of {len(rows)}")
    flush()
    return pd.DataFrame(rows), features
