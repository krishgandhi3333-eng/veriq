"""Video metadata, weights download and browser-friendly preview."""
import logging
import shutil
import subprocess
from pathlib import Path

import cv2

import download_weights

log = logging.getLogger("veriq")


def video_info(path):
    """Read basic metadata. Raises ValueError for corrupted or unsupported files."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("This file could not be opened as a video. It may be corrupted or unsupported.")
        ok, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not ok or not fps or not 0 < fps < 1000:
            raise ValueError("No readable video frames or frame rate. The file may be corrupted.")
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        height, width = frame.shape[:2]
        return {
            "fps": round(fps, 3),
            "duration_sec": round(count / fps, 2) if count > 0 else None,
            "resolution": f"{width} x {height}",
            "size_mb": round(Path(path).stat().st_size / 1e6, 2),
        }
    finally:
        cap.release()


def ensure_weights():
    """Download and verify the weights. Raises RuntimeError with a clear message."""
    try:
        download_weights.main()
    except (Exception, SystemExit) as error:
        log.exception("Weight download failed")
        raise RuntimeError(
            f"Model weights could not be downloaded, so no analysis was run ({error})."
        ) from error
    return download_weights.PATH


def make_preview(source, target):
    """Convert to H.264 MP4 so browsers can play AVI/MOV. Returns None on failure."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None
    command = [ffmpeg, "-y", "-loglevel", "error", "-i", str(source),
               "-vf", "scale='min(720,iw)':-2", "-c:v", "libx264", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-c:a", "aac", str(target)]
    try:
        subprocess.run(command, check=True, timeout=180, capture_output=True)
    except (subprocess.SubprocessError, OSError):
        log.exception("Preview conversion failed")
        return None
    return target
