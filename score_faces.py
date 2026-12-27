"""Task 2: score the face crops made by extract_faces.py.

Usage:  python score_faces.py outputs/<video name>
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from download_weights import PATH as WEIGHTS
from veriq.spatial import load_model, predict


def score(folder, model, device):
    """Write predictions.csv and return its rows. Frames without a face stay blank."""
    folder = Path(folder)
    with open(folder / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))

    with_face = [r for r in rows if r["face_found"] == "1"]
    for start in range(0, len(with_face), 16):  # small batches keep memory low
        chunk = with_face[start:start + 16]
        faces = []
        for r in chunk:
            data = np.fromfile(folder / r["crop_file"], np.uint8)
            face = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if face is None:
                raise ValueError(f"Could not read crop: {r['crop_file']}")
            faces.append(face)
        for r, p in zip(chunk, predict(model, device, faces)):
            r["fake_probability"] = f"{p:.4f}"

    fields = ["frame_index", "time_sec", "face_found", "crop_file", "fake_probability"]
    with open(folder / "predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description="Score face crops.")
    parser.add_argument("folder", help="output folder from extract_faces.py")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not (folder / "manifest.csv").exists():
        raise SystemExit(f"No manifest.csv in {folder}. Run extract_faces.py first.")
    with open(folder / "manifest.csv", newline="") as f:
        if not any(r["face_found"] == "1" for r in csv.DictReader(f)):
            (folder / "predictions.csv").unlink(missing_ok=True)
            print("Inconclusive: no face was found, so there is nothing to score.")
            return
    if not WEIGHTS.exists():
        raise SystemExit("Weights missing. Run: python download_weights.py")

    model, device = load_model(WEIGHTS)
    print(f"Running on: {device}")
    rows = score(folder, model, device)
    scored = [r for r in rows if r.get("fake_probability")]
    values = [float(r["fake_probability"]) for r in scored]
    print(f"Scored {len(scored)} of {len(rows)} sampled frames.")
    print(f"Fake probability: min {min(values):.3f}, mean {np.mean(values):.3f}, max {max(values):.3f}")
    print(f"Saved: {folder / 'predictions.csv'}")


if __name__ == "__main__":
    main()
