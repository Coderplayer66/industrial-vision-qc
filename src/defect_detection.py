"""Rule-based defect detection for synthetic industrial parts."""

from __future__ import annotations

import cv2
import numpy as np


def _inside_part(mask: np.ndarray, contour: np.ndarray) -> bool:
    x, y, w, h = cv2.boundingRect(contour)
    crop = mask[y : y + h, x : x + w]
    return crop.size > 0 and cv2.countNonZero(crop) > 0


def detect_black_spots(gray: np.ndarray, part_mask: np.ndarray, config: dict) -> list[dict]:
    threshold = int(config.get("black_spot_threshold", 70))
    min_area = float(config.get("black_spot_min_area", 8))
    _, dark = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)
    dark = cv2.bitwise_and(dark, dark, mask=part_mask)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    defects = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            if aspect_ratio > 3.5:
                continue
            defects.append({"type": "black_spot", "bbox": (x, y, w, h), "area": float(area), "score": min(area / 100.0, 1.0)})
    return defects


def detect_scratches(gray: np.ndarray, edges: np.ndarray, part_mask: np.ndarray, config: dict) -> list[dict]:
    _, dark = cv2.threshold(gray, int(config.get("black_spot_threshold", 70)), 255, cv2.THRESH_BINARY_INV)
    dark = cv2.bitwise_and(dark, dark, mask=part_mask)
    scratch_mask = dark
    scratch_mask = cv2.dilate(scratch_mask, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(scratch_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = float(config.get("scratch_min_area", 20))
    min_ratio = float(config.get("scratch_aspect_ratio", 4.0))
    defects = []
    lines = cv2.HoughLinesP(scratch_mask, 1, np.pi / 180, threshold=35, minLineLength=70, maxLineGap=12)
    if lines is not None:
        for line in lines[:8]:
            x1, y1, x2, y2 = line[0]
            length = float(np.hypot(x2 - x1, y2 - y1))
            if length < 70:
                continue
            x, y = min(x1, x2), min(y1, y2)
            w, h = abs(x2 - x1), abs(y2 - y1)
            bbox = (int(x), int(y), int(max(w, 6)), int(max(h, 6)))
            defects.append({"type": "scratch", "bbox": bbox, "area": length, "score": min(length / 180.0, 1.0)})

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or not _inside_part(part_mask, contour):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        ratio = max(w, h) / max(min(w, h), 1)
        if ratio >= min_ratio and max(w, h) > 45:
            defects.append({"type": "scratch", "bbox": (x, y, w, h), "area": float(area), "score": min(ratio / 10.0, 1.0)})
    return defects


def detect_edge_missing(contour: np.ndarray | None, config: dict) -> list[dict]:
    if contour is None:
        return []

    contour_area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return []

    missing_score = (hull_area - contour_area) / hull_area
    threshold = float(config.get("edge_missing_score_threshold", 0.04))
    if missing_score < threshold:
        return []

    x, y, w, h = cv2.boundingRect(contour)
    return [{"type": "edge_missing", "bbox": (x, y, w, h), "area": float(hull_area - contour_area), "score": float(missing_score)}]


def remove_duplicate_defects(defects: list[dict]) -> list[dict]:
    """Keep rules simple while avoiding excessive duplicate boxes."""
    unique: list[dict] = []
    for defect in defects:
        x, y, w, h = defect["bbox"]
        duplicate = False
        for existing in unique:
            ex, ey, ew, eh = existing["bbox"]
            close_center = abs((x + w / 2) - (ex + ew / 2)) < 10 and abs((y + h / 2) - (ey + eh / 2)) < 10
            if defect["type"] == existing["type"] and close_center:
                duplicate = True
                break
        if not duplicate:
            unique.append(defect)
    return unique


def detect_defects(image: np.ndarray, preprocessed: dict[str, np.ndarray], localization: dict, config: dict) -> tuple[list[dict], np.ndarray]:
    """Detect defects and draw annotations on a result image."""
    gray = preprocessed["gray"]
    part_mask = localization["mask"]
    contour = localization.get("contour")

    defects = []
    defects.extend(detect_black_spots(gray, part_mask, config))
    defects.extend(detect_scratches(gray, preprocessed["edges"], part_mask, config))
    defects.extend(detect_edge_missing(contour, config))
    defects = remove_duplicate_defects(defects)

    annotated = image.copy()
    if contour is not None:
        cv2.drawContours(annotated, [contour], -1, (0, 180, 255), 2)

    colors = {"black_spot": (0, 0, 255), "scratch": (255, 0, 0), "edge_missing": (0, 0, 180)}
    for defect in defects:
        x, y, w, h = defect["bbox"]
        color = colors.get(defect["type"], (0, 0, 255))
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        cv2.putText(annotated, defect["type"], (x, max(y - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    return defects, annotated
