"""Dimensional metrology for concentric metal castings."""

from __future__ import annotations

import cv2
import numpy as np


def measure_part(localization: dict, config: dict) -> dict:
    """Convert concentric casting geometry into calibrated millimeter metrics."""
    px_per_mm = float(config.get("pixel_per_mm", 4.0))
    if not localization.get("found", False):
        return {
            "outer_diameter_mm": 0.0,
            "cavity_diameter_mm": 0.0,
            "bore_diameter_mm": 0.0,
            "flange_area_mm2": 0.0,
            "concentricity_offset_mm": 0.0,
        }

    r_outer = float(localization["r_outer_px"])
    r_cav = float(localization["r_cavity_px"])
    r_bore = float(localization.get("r_bore_px", 0.0))
    cx_out, cy_out = localization["center_out"]
    cx_in, cy_in = localization["center_in"]

    offset_px = float(np.hypot(cx_out - cx_in, cy_out - cy_in))
    flange_area_px = float(cv2.countNonZero(localization["mask"]))

    return {
        "outer_diameter_mm": round((2.0 * r_outer) / px_per_mm, 2),
        "cavity_diameter_mm": round((2.0 * r_cav) / px_per_mm, 2),
        "bore_diameter_mm": round((2.0 * r_bore) / px_per_mm, 2),
        "flange_area_mm2": round(flange_area_px / (px_per_mm ** 2), 2),
        "concentricity_offset_mm": round(offset_px / px_per_mm, 2),
    }
