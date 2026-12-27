"""Find the largest face in a frame and crop it (OpenCV built-in detector)."""
import cv2

_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_largest_face(frame):
    """Return (x, y, w, h) of the largest face, or None if no face is found."""
    gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    faces = _detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None
    return tuple(int(v) for v in max(faces, key=lambda f: f[2] * f[3]))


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
