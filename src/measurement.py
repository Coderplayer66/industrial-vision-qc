"""Measure part dimensions from localization results."""

from __future__ import annotations

import cv2
import numpy as np


def detect_holes(part_mask: np.ndarray, contour: np.ndarray | None) -> list[dict]:
    """Detect simple inner holes using contour hierarchy."""
    if contour is None:
        return []

    contours, hierarchy = cv2.findContours(part_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return []

    holes: list[dict] = []
    for index, candidate in enumerate(contours):
        parent_index = hierarchy[0][index][3]
        area = cv2.contourArea(candidate)
        if parent_index >= 0 and area > 100:
            (_, _), radius = cv2.minEnclosingCircle(candidate)
            holes.append({"area_px": float(area), "diameter_px": float(radius * 2)})
    return holes


def measure_part(localization: dict, config: dict) -> dict:
    """Convert pixel geometry into millimeter measurements."""
    pixel_per_mm = float(config.get("pixel_per_mm", 10.0))
    contour = localization.get("contour")

    if contour is None:
        return {
            "length_mm": 0.0,
            "width_mm": 0.0,
            "area_mm2": 0.0,
            "hole_count": 0,
            "hole_diameters_mm": [],
        }

    rect = localization["min_area_rect"]
    width_px, height_px = rect[1]
    length_px = max(width_px, height_px)
    width_px = min(width_px, height_px)
    area_px = cv2.contourArea(contour)

    holes = detect_holes(localization["mask"], contour)
    hole_diameters_mm = [round(hole["diameter_px"] / pixel_per_mm, 2) for hole in holes]

    return {
        "length_mm": round(length_px / pixel_per_mm, 2),
        "width_mm": round(width_px / pixel_per_mm, 2),
        "area_mm2": round(area_px / (pixel_per_mm**2), 2),
        "hole_count": len(holes),
        "hole_diameters_mm": hole_diameters_mm,
    }
