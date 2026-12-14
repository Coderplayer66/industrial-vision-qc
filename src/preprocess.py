"""Image preprocessing helpers for real metal casting inspection."""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_image(image: np.ndarray, config: dict) -> dict[str, np.ndarray]:
    """Run grayscale conversion, CLAHE normalization, cavity segmentation, and Canny edges."""
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    clip = float(config.get("clahe_clip_limit", 2.0))
    grid = int(config.get("clahe_tile_grid", 8))
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(gray)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    cavity_thresh = int(config.get("cavity_dark_threshold", 60))
    binary = (blurred < cavity_thresh).astype(np.uint8) * 255
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    edges = cv2.Canny(
        cv2.GaussianBlur(clahe, (5, 5), 0),
        int(config.get("canny_low", 45)),
        int(config.get("canny_high", 135)),
    )

    return {
        "gray": gray,
        "clahe": clahe,
        "blurred": blurred,
        "binary": binary,
        "edges": edges,
        "opened": opened,
        "closed": closed,
    }
