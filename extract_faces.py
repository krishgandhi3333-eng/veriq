"""Task 1: extract face crops and timestamps from a video.

Usage:  python extract_faces.py path/to/video.mp4
"""
import argparse
import csv
from pathlib import Path

import cv2

from veriq.faces import crop_face, detect_largest_face
from veriq.video import sample_frames


def extract(video_path, out_dir, target_fps=8.0, max_frames=240):
    """Save face crops and a manifest.csv. Returns (sampled, with_face)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.png"):
        old.unlink()  # remove crops left over from an earlier run

    sampled = with_face = 0
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame_index", "time_sec", "face_found", "crop_file"])
        for index, time_sec, frame in sample_frames(video_path, target_fps, max_frames):
            sampled += 1
            box = detect_largest_face(frame)
            name = ""
            if box is not None:
                name = f"frame_{index:06d}.png"
                ok, buffer = cv2.imencode(".png", crop_face(frame, box))
                if not ok:
                    raise RuntimeError("Could not encode a face crop.")
                (out_dir / name).write_bytes(buffer.tobytes())
                with_face += 1
            writer.writerow([index, f"{time_sec:.3f}", int(box is not None), name])
    return sampled, with_face


def main():
    parser = argparse.ArgumentParser(description="Extract face crops from a video.")
    parser.add_argument("video")
    parser.add_argument("--out", help="output folder (default: outputs/<video name>)")
    args = parser.parse_args()

    out_dir = args.out or Path("outputs") / Path(args.video).stem
    sampled, with_face = extract(args.video, out_dir)
    print(f"Sampled {sampled} frames, found a face in {with_face}.")
    print(f"Saved to: {out_dir}")
    if sampled == 0:
        print("Warning: no frames could be read from this video.")
    elif with_face == 0:
        print("Warning: no face found. This video cannot be analysed (Inconclusive).")


if __name__ == "__main__":
    main()
