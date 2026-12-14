"""Locate the main part body and inner holes in an image."""

from __future__ import annotations

import cv2
import numpy as np


def locate_part(image: np.ndarray, preprocessed: dict[str, np.ndarray], config: dict) -> dict:
    """Find the largest outer contour and build a part mask preserving inner holes."""
    mask = preprocessed["closed"]
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    min_part_area = float(config.get("min_part_area", 10000))

    outer_candidates = []
    if hierarchy is not None:
        for idx, candidate in enumerate(contours):
            parent_idx = hierarchy[0][idx][3]
            if parent_idx == -1 and cv2.contourArea(candidate) >= min_part_area:
                outer_candidates.append((idx, candidate))

    if not outer_candidates:
        return {
            "found": False,
            "roi": image,
            "contour": None,
            "bbox": (0, 0, image.shape[1], image.shape[0]),
            "min_area_rect": None,
            "mask": np.zeros(image.shape[:2], dtype=np.uint8),
        }

    outer_idx, contour = max(outer_candidates, key=lambda pair: cv2.contourArea(pair[1]))
    x, y, w, h = cv2.boundingRect(contour)
    min_area_rect = cv2.minAreaRect(contour)

    part_mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.drawContours(part_mask, [contour], -1, 255, -1)
    if hierarchy is not None:
        for idx, candidate in enumerate(contours):
            if hierarchy[0][idx][3] == outer_idx and cv2.contourArea(candidate) > 100:
                cv2.drawContours(part_mask, [candidate], -1, 0, -1)
    roi = image[y : y + h, x : x + w].copy()

    return {
        "found": True,
        "roi": roi,
        "contour": contour,
        "bbox": (x, y, w, h),
        "min_area_rect": min_area_rect,
        "mask": part_mask,
    }
