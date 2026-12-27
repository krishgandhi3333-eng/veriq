"""Run the real detector on transformed frames and compare with the original scores."""
import cv2
import numpy as np
import pandas as pd

from veriq import config
from veriq.faces import crop_face
from veriq.spatial import predict
from veriq.video import sample_frames

DEFAULTS = {"jpeg_quality": 30, "blur_sigma": 1.5, "crop_scale": 1.1,
            "resize_factor": 0.5, "brightness": 0.7}


def jpeg(frame, quality):
    ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG compression failed.")
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def variants(frame, box, s):
    """One face crop per transformation."""
    small = cv2.resize(frame, None, fx=s["resize_factor"], fy=s["resize_factor"], interpolation=cv2.INTER_AREA)
    resized = cv2.resize(small, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
    return {
        "JPEG compression": crop_face(jpeg(frame, s["jpeg_quality"]), box),
        "Gaussian blur": crop_face(cv2.GaussianBlur(frame, (0, 0), s["blur_sigma"]), box),
        "Cropping": crop_face(frame, box, scale=s["crop_scale"]),
        "Resizing": crop_face(resized, box),
        "Brightness change": crop_face(cv2.convertScaleAbs(frame, alpha=s["brightness"]), box),
    }


def run_stress(video_path, table, model, device, max_frames, settings=None,
               n_test=12, progress=lambda f, t: None):
    """Return (per-frame results, summary per transformation), or (None, None) with no faces."""
    settings = {**DEFAULTS, **(settings or {})}
    faces = table[table.face_found]
    if faces.empty:
        return None, None
    picks = faces.iloc[np.unique(np.linspace(0, len(faces) - 1, min(n_test, len(faces))).astype(int))]
    wanted = {int(r.frame_index): r for r in picks.itertuples()}

    records = []
    for index, _, frame in sample_frames(video_path, 8.0, max_frames):
        row = wanted.get(index)
        if row is None:
            continue
        crops = variants(frame, row.box, settings)
        for name, score in zip(crops, predict(model, device, list(crops.values()))):
            records.append({"time_sec": row.time_sec, "transformation": name,
                            "original": row.score, "transformed": score,
                            "difference": score - row.score})
        done = len(records) // 5
        progress(done / len(wanted), f"Stress testing: frame {done} of {len(wanted)}")

    detail = pd.DataFrame(records)
    t = config.SCORE_THRESHOLD
    detail["same_side"] = (detail.original >= t) == (detail.transformed >= t)
    summary = detail.groupby("transformation", sort=False).agg(
        frames=("difference", "size"),
        original_mean=("original", "mean"),
        transformed_mean=("transformed", "mean"),
        mean_abs_difference=("difference", lambda d: d.abs().mean()),
        max_abs_difference=("difference", lambda d: d.abs().max()),
        agreement=("same_side", "mean"),
    ).reset_index()
    return detail, summary
