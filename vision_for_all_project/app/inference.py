import cv2
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ultralytics import YOLO
from utils.braille_mapping import pattern_to_letter
from utils.preprocess import preprocess_image

MODEL_PATH = "models/best.pt"


def load_model():
    """Load the trained YOLOv8 model."""
    return YOLO(MODEL_PATH)


def detect_braille_cells(model, image: np.ndarray) -> list:
    """
    Run YOLO detection. Returns bounding boxes sorted
    left-to-right, top-to-bottom (reading order).
    """
    results = model(image, conf=0.4)
    boxes = []
    for r in results:
        for box in r.boxes.xyxy.cpu().numpy():
            x1, y1, x2, y2 = map(int, box)
            boxes.append((x1, y1, x2, y2))
    boxes.sort(key=lambda b: (b[1] // 50, b[0]))
    return boxes


def extract_dot_pattern(cell_roi: np.ndarray) -> str:
    """
    Divide a Braille cell ROI into 6 regions and detect raised dots.
    Returns a 6-bit binary string, e.g. '101000'.
    Layout:
        dot1 dot4
        dot2 dot5
        dot3 dot6
    """
    h, w = cell_roi.shape[:2]
    th = h // 3
    hw = w // 2
    regions = [
        cell_roi[0:th,    0:hw],     # dot 1
        cell_roi[th:2*th, 0:hw],     # dot 2
        cell_roi[2*th:h,  0:hw],     # dot 3
        cell_roi[0:th,    hw:w],     # dot 4
        cell_roi[th:2*th, hw:w],     # dot 5
        cell_roi[2*th:h,  hw:w],     # dot 6
    ]
    THRESHOLD = 0.15  # fraction of bright pixels = dot present
    pattern = ""
    for region in regions:
        ratio = np.sum(region > 127) / max(region.size, 1)
        pattern += "1" if ratio > THRESHOLD else "0"
    return pattern


def image_to_text(model, image: np.ndarray) -> str:
    """
    Full pipeline:
        image → preprocess → YOLO detect → dot pattern → letters → text
    """
    preprocessed = preprocess_image(image)
    boxes = detect_braille_cells(model, image)
    text = ""
    for (x1, y1, x2, y2) in boxes:
        roi = preprocessed[y1:y2, x1:x2]
        pattern = extract_dot_pattern(roi)
        text += pattern_to_letter(pattern)
    return text.strip()
