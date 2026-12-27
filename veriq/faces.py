"""Find the largest face in a frame (OpenCV YuNet, MIT licence) and crop it."""
from pathlib import Path

import cv2

MODEL = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"
DETECT_SIDE = 640  # detect on a smaller copy to save time
MIN_CONFIDENCE = 0.8

_detector = cv2.FaceDetectorYN.create(str(MODEL), "", (320, 320), MIN_CONFIDENCE)


def detect_largest_face(frame):
    """Return (x, y, w, h) of the largest face, or None if no face is found."""
    scale = min(1.0, DETECT_SIDE / max(frame.shape[:2]))
    small = frame if scale == 1 else cv2.resize(frame, None, fx=scale, fy=scale,
                                                interpolation=cv2.INTER_AREA)
    _detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = _detector.detect(small)
    if faces is None:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])[:4] / scale
    if min(w, h) < 40:
        return None
    return int(round(x)), int(round(y)), int(round(w)), int(round(h))


def crop_face(frame, box, scale=1.3, size=256):
    """Square crop around the face with some margin, resized to size x size."""
    x, y, w, h = box
    side = int(round(max(w, h) * scale))
    left = x + w // 2 - side // 2
    top = y + h // 2 - side // 2

    height, width = frame.shape[:2]
    pad_left, pad_top = max(0, -left), max(0, -top)
    pad_right, pad_bottom = max(0, left + side - width), max(0, top + side - height)
    if pad_left or pad_top or pad_right or pad_bottom:
        frame = cv2.copyMakeBorder(frame, pad_top, pad_bottom, pad_left, pad_right,
                                   cv2.BORDER_CONSTANT)
    left, top = left + pad_left, top + pad_top

    crop = frame[top:top + side, left:left + side]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
