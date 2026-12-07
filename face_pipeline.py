"""
Face detection and preprocessing, shared by dataset prep and live inference.

Both prepare_dataset.py and live_demo.py import from here so training and
inference images are processed identically (avoids train/inference skew).
"""

import cv2
import numpy as np

# Shared between training and inference. Changing either requires re-cropping
# the dataset and retraining.
INPUT_SIZE = 224      # model input resolution
CROP_MARGIN = 0.25    # padding around the detected face box, as a fraction of its size

# Model output index -> class name. Alphabetical to match ImageFolder's label order.
CLASS_NAMES = ["Heart", "Oblong", "Oval", "Round", "Square"]


def make_detector():
    """Load OpenCV's bundled frontal-face Haar cascade."""
    # Must use the full path: a bare filename gives an empty classifier
    # without raising.
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml" #type: ignore
    detector = cv2.CascadeClassifier(path)
    if detector.empty():
        raise RuntimeError(f"Could not load Haar cascade from {path}")
    return detector


def detect_largest_face(detector, frame_bgr):
    """Return (x, y, w, h) of the largest detected face, or None."""
    # Grayscale is only used for detection; the crop is taken from the colour frame.
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # improves detection in poor lighting

    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                      minSize=(60, 60))
    if len(faces) == 0:
        return None

    return max(faces, key=lambda b: b[2] * b[3])  # largest by area


def crop_face(frame_bgr, box, margin=CROP_MARGIN):
    """
    Square, padded crop around a face box. Returns None if it falls off-frame.

    Kept square so the resize doesn't distort face proportions. Padded because
    the detector box is tight and cuts off the jawline, chin and hairline.
    """
    x, y, w, h = box
    frame_h, frame_w = frame_bgr.shape[:2]

    # Square centred on the box, expanded by the margin.
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + 2 * margin)

    x0 = max(0, int(cx - side / 2))
    y0 = max(0, int(cy - side / 2))
    x1 = min(frame_w, int(cx + side / 2))
    y1 = min(frame_h, int(cy + side / 2))

    if x1 <= x0 or y1 <= y0:
        return None

    crop = frame_bgr[y0:y1, x0:x1]

    # Clamping to the frame edge can make the crop non-square; pad it back
    # rather than stretching on resize.
    ch, cw = crop.shape[:2]
    if ch != cw:
        size = max(ch, cw)
        dv, dh = size - ch, size - cw
        crop = cv2.copyMakeBorder(crop, dv // 2, dv - dv // 2,
                                  dh // 2, dh - dh // 2, cv2.BORDER_REPLICATE)
    return crop


def preprocess(crop_bgr):
    """
    BGR face crop -> normalized float32 tensor of shape (3, INPUT_SIZE, INPUT_SIZE).

    Steps: resize, BGR->RGB, scale to [0, 1], ImageNet normalization, HWC->CHW.
    No batch dimension; callers add it.
    """
    img = cv2.resize(crop_bgr, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0

    # ImageNet mean/std
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std

    img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
    return np.ascontiguousarray(img, dtype=np.float32)
