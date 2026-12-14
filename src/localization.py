"""Locate the main part body in an image."""

from __future__ import annotations

import cv2
import numpy as np


def locate_part(image: np.ndarray, preprocessed: dict[str, np.ndarray], config: dict) -> dict:
    """Find the largest valid contour and return ROI plus geometry data."""
    mask = preprocessed["closed"]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_part_area = float(config.get("min_part_area", 10000))

    valid_contours = [contour for contour in contours if cv2.contourArea(contour) >= min_part_area]
    if not valid_contours:
        return {
            "found": False,
            "roi": image,
            "contour": None,
            "bbox": (0, 0, image.shape[1], image.shape[0]),
            "min_area_rect": None,
            "mask": np.zeros(image.shape[:2], dtype=np.uint8),
        }

    contour = max(valid_contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(contour)
    min_area_rect = cv2.minAreaRect(contour)

    part_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.drawContours(part_mask, [contour], -1, 255, -1)
    roi = image[y : y + h, x : x + w].copy()

    return {
        "found": True,
        "roi": roi,
        "contour": contour,
        "bbox": (x, y, w, h),
        "min_area_rect": min_area_rect,
        "mask": part_mask,
    }
