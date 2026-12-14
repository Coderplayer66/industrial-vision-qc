"""Unit tests for the rule-based OpenCV industrial vision QC pipeline."""

from __future__ import annotations

import unittest

import cv2
import numpy as np
import yaml

from src.decision import make_decision
from src.defect_detection import detect_defects
from src.localization import locate_part
from src.measurement import measure_part
from src.preprocess import preprocess_image

DEFAULT_CONFIG = {
    "pixel_per_mm": 10.0,
    "length_min": 25.0,
    "length_max": 65.0,
    "width_min": 20.0,
    "width_max": 45.0,
    "max_black_spot_area": 40.0,
    "max_scratch_count": 2,
    "max_total_defect_area": 120.0,
    "min_part_area": 10000,
    "threshold_value": 220,
    "canny_low": 50,
    "canny_high": 150,
    "black_spot_threshold": 70,
    "black_spot_min_area": 8,
    "scratch_min_area": 20,
    "scratch_aspect_ratio": 4.0,
    "edge_missing_score_threshold": 0.012,
}


def _make_clean_plate() -> np.ndarray:
    img = np.full((480, 640, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (120, 140), (540, 400), (178, 184, 188), -1)
    cv2.rectangle(img, (120, 140), (540, 400), (110, 115, 120), 3)
    for cx, cy in [(210, 210), (450, 210), (210, 330), (450, 330)]:
        cv2.circle(img, (cx, cy), 28, (245, 245, 245), -1)
        cv2.circle(img, (cx, cy), 28, (105, 110, 115), 2)
    return img


def _run_pipeline(image: np.ndarray) -> tuple[dict, list[dict], dict]:
    prep = preprocess_image(image, DEFAULT_CONFIG)
    loc = locate_part(image, prep, DEFAULT_CONFIG)
    meas = measure_part(loc, DEFAULT_CONFIG)
    defects, _ = detect_defects(image, prep, loc, DEFAULT_CONFIG)
    dec = make_decision(meas, defects, DEFAULT_CONFIG)
    return meas, defects, dec


class TestIndustrialVisionQC(unittest.TestCase):
    def test_clean_plate_passes_within_tolerance(self) -> None:
        img = _make_clean_plate()
        meas, defects, dec = _run_pipeline(img)
        self.assertEqual(dec["result"], "PASS")
        self.assertEqual(dec["reason"], "within_tolerance")
        self.assertEqual(len(defects), 0)
        self.assertEqual(meas["hole_count"], 4)
        self.assertGreater(meas["area_mm2"], 1000.0)
        self.assertAlmostEqual(meas["length_mm"], 42.0, delta=0.8)
        self.assertAlmostEqual(meas["width_mm"], 26.0, delta=0.8)

    def test_clean_washer_detects_center_hole(self) -> None:
        img = np.full((480, 640, 3), 245, dtype=np.uint8)
        cv2.circle(img, (320, 240), 145, (175, 181, 185), -1)
        cv2.circle(img, (320, 240), 145, (105, 110, 115), 3)
        cv2.circle(img, (320, 240), 58, (245, 245, 245), -1)
        cv2.circle(img, (320, 240), 58, (105, 110, 115), 2)
        meas, defects, dec = _run_pipeline(img)
        self.assertEqual(dec["result"], "PASS")
        self.assertEqual(len(defects), 0)
        self.assertEqual(meas["hole_count"], 1)
        self.assertAlmostEqual(meas["hole_diameters_mm"][0], 11.6, delta=0.8)

    def test_black_spot_fails_area_check(self) -> None:
        img = _make_clean_plate()
        cv2.circle(img, (330, 270), 12, (20, 20, 20), -1)
        _, defects, dec = _run_pipeline(img)
        self.assertEqual(dec["result"], "FAIL")
        self.assertTrue(any(d["type"] == "black_spot" for d in defects))

    def test_scratch_fails_inspection(self) -> None:
        img = _make_clean_plate()
        cv2.line(img, (220, 270), (440, 280), (25, 25, 25), 4)
        _, defects, dec = _run_pipeline(img)
        self.assertEqual(dec["result"], "FAIL")
        self.assertTrue(any(d["type"] == "scratch" for d in defects))

    def test_edge_chip_detected_via_convex_hull(self) -> None:
        img = _make_clean_plate()
        chip = np.array([[500, 155], [544, 180], [532, 235], [495, 210]], dtype=np.int32)
        cv2.fillPoly(img, [chip], (245, 245, 245))
        _, defects, dec = _run_pipeline(img)
        self.assertEqual(dec["result"], "FAIL")
        self.assertTrue(any(d["type"] == "edge_missing" for d in defects))

    def test_missing_part_reports_failure(self) -> None:
        blank = np.full((480, 640, 3), 245, dtype=np.uint8)
        meas, _, dec = _run_pipeline(blank)
        self.assertEqual(meas["length_mm"], 0.0)
        self.assertEqual(dec["result"], "FAIL")


if __name__ == "__main__":
    unittest.main()
