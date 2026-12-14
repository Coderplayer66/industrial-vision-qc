"""Image preprocessing helpers used by localization and defect detection."""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_image(image: np.ndarray, config: dict) -> dict[str, np.ndarray]:
    """Run common OpenCV preprocessing steps and return intermediate images."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    threshold_value = int(config.get("threshold_value", 120))
    _, binary = cv2.threshold(blurred, threshold_value, 255, cv2.THRESH_BINARY_INV)

    edges = cv2.Canny(
        blurred,
        int(config.get("canny_low", 50)),
        int(config.get("canny_high", 150)),
    )

    kernel = np.ones((5, 5), np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)

    return {
        "gray": gray,
        "blurred": blurred,
        "binary": binary,
        "edges": edges,
        "opened": opened,
        "closed": closed,
    }
