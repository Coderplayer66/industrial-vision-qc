"""CSV report writing utilities for real metal casting inspection."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


REPORT_COLUMNS = [
    "image_name",
    "timestamp",
    "result",
    "reason",
    "outer_diameter_mm",
    "cavity_diameter_mm",
    "bore_diameter_mm",
    "concentricity_offset_mm",
    "flange_area_mm2",
    "pit_peak",
    "lip_peak",
    "rim_area_px",
    "rim_roughness_px",
    "defect_count",
    "defect_types",
    "output_image_path",
]


def build_report_row(
    image_name: str,
    measurement: dict,
    defects: list[dict],
    decision: dict,
    output_image_path: str,
    diagnostics: dict | None = None,
) -> dict:
    defect_types = sorted({defect["type"] for defect in defects})
    diag = diagnostics or {}
    return {
        "image_name": image_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "result": decision["result"],
        "reason": decision["reason"],
        "outer_diameter_mm": measurement.get("outer_diameter_mm", 0.0),
        "cavity_diameter_mm": measurement.get("cavity_diameter_mm", 0.0),
        "bore_diameter_mm": measurement.get("bore_diameter_mm", 0.0),
        "concentricity_offset_mm": measurement.get("concentricity_offset_mm", 0.0),
        "flange_area_mm2": measurement.get("flange_area_mm2", 0.0),
        "pit_peak": diag.get("pit_peak", 0.0),
        "lip_peak": diag.get("lip_peak", 0.0),
        "rim_area_px": diag.get("rim_area_px", 0.0),
        "rim_roughness_px": diag.get("rim_roughness_px", 0),
        "defect_count": len(defects),
        "defect_types": ",".join(defect_types) if defect_types else "none",
        "output_image_path": output_image_path,
    }


def write_report(rows: list[dict], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=REPORT_COLUMNS).to_csv(output_path, index=False)
    return output_path
