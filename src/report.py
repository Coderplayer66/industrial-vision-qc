"""CSV report writing utilities."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd


REPORT_COLUMNS = [
    "image_name",
    "timestamp",
    "result",
    "reason",
    "length_mm",
    "width_mm",
    "area_mm2",
    "defect_count",
    "defect_types",
    "output_image_path",
]


def build_report_row(image_name: str, measurement: dict, defects: list[dict], decision: dict, output_image_path: str) -> dict:
    defect_types = sorted({defect["type"] for defect in defects})
    return {
        "image_name": image_name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "result": decision["result"],
        "reason": decision["reason"],
        "length_mm": measurement.get("length_mm", 0),
        "width_mm": measurement.get("width_mm", 0),
        "area_mm2": measurement.get("area_mm2", 0),
        "defect_count": len(defects),
        "defect_types": ",".join(defect_types) if defect_types else "none",
        "output_image_path": output_image_path,
    }


def write_report(rows: list[dict], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=REPORT_COLUMNS).to_csv(output_path, index=False)
    return output_path
