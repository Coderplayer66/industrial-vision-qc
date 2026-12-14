"""Automated unit tests for the real metal casting OpenCV AOI pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from src.decision import make_decision
from src.defect_detection import detect_defects
from src.localization import locate_part
from src.main import load_config
from src.measurement import measure_part
from src.preprocess import preprocess_image


REPO_ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = REPO_ROOT / "data" / "test"


class TestRealCastingQCPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config()

    def _run_file(self, filename: str):
        path = TEST_DIR / filename
        self.assertTrue(path.exists(), f"Missing real casting fixture: {path}")
        image = cv2.imread(str(path))
        self.assertIsNotNone(image)
        prep = preprocess_image(image, self.config)
        loc = locate_part(image, prep, self.config)
        meas = measure_part(loc, self.config)
        defects, annotated, diag = detect_defects(image, prep, loc, self.config)
        dec = make_decision(meas, defects, self.config, diag)
        return prep, loc, meas, defects, annotated, diag, dec

    def test_clean_casting_passes_within_tolerance(self) -> None:
        _, loc, meas, defects, _, _, dec = self._run_file("cast_ok_0_661.jpeg")
        self.assertTrue(loc["found"])
        self.assertEqual(dec["result"], "PASS")
        self.assertEqual(len(defects), 0)
        self.assertGreater(meas["outer_diameter_mm"], 80.0)
        self.assertGreater(meas["cavity_diameter_mm"], 45.0)
        self.assertGreater(meas["bore_diameter_mm"], 15.0)

    def test_pinhole_casting_detects_blowhole(self) -> None:
        _, loc, _, defects, _, diag, dec = self._run_file("cast_def_0_4708.jpeg")
        self.assertTrue(loc["found"])
        self.assertEqual(dec["result"], "FAIL")
        self.assertIn("pinhole_blowhole", {d["type"] for d in defects})
        self.assertGreaterEqual(diag["pit_peak"], self.config["pit_peak_fail_threshold"])

    def test_multi_defect_casting_detects_pinhole_and_rim_burr(self) -> None:
        _, _, _, defects, _, _, dec = self._run_file("cast_def_0_4971.jpeg")
        self.assertEqual(dec["result"], "FAIL")
        types = {d["type"] for d in defects}
        self.assertIn("pinhole_blowhole", types)
        self.assertIn("rim_burr", types)

    def test_inner_lip_cavity_detected(self) -> None:
        _, _, _, defects, _, diag, dec = self._run_file("cast_def_0_4026.jpeg")
        self.assertEqual(dec["result"], "FAIL")
        self.assertIn("lip_cavity", {d["type"] for d in defects})
        self.assertGreaterEqual(diag["lip_peak"], self.config["lip_peak_fail_threshold"])

    def test_dual_center_localization_bounds_parallax(self) -> None:
        _, loc, meas, _, _, _, _ = self._run_file("cast_ok_0_8079.jpeg")
        self.assertTrue(loc["found"])
        self.assertGreater(loc["r_outer_px"], loc["r_cavity_px"])
        self.assertGreater(loc["r_cavity_px"], loc["r_bore_px"])
        self.assertLessEqual(meas["concentricity_offset_mm"], 3.0)

    def test_polar_diagnostics_generated_with_valid_shapes(self) -> None:
        _, _, _, _, annotated, diag, _ = self._run_file("cast_def_0_5302.jpeg")
        self.assertEqual(annotated.shape, (512, 512, 3))
        self.assertEqual(diag["polar_vis"].shape[0], 360)
        self.assertEqual(diag["polar_vis"].shape[2], 3)
        self.assertEqual(diag["residual_vis"].shape[0], 360)
        self.assertEqual(diag["residual_vis"].shape[2], 3)

    def test_blank_frame_reports_part_not_localized(self) -> None:
        blank = np.full((512, 512, 3), 240, dtype=np.uint8)
        prep = preprocess_image(blank, self.config)
        loc = locate_part(blank, prep, self.config)
        meas = measure_part(loc, self.config)
        defects, _, diag = detect_defects(blank, prep, loc, self.config)
        dec = make_decision(meas, defects, self.config, diag)
        self.assertFalse(loc["found"])
        self.assertEqual(dec["result"], "FAIL")
        self.assertIn("part_not_localized", dec["reason"])


if __name__ == "__main__":
    unittest.main()
