"""PASS / FAIL decision rules."""

from __future__ import annotations

from collections import Counter


def make_decision(measurement: dict, defects: list[dict], config: dict, anomaly_score: float | None = None) -> dict:
    reasons: list[str] = []
    length = float(measurement.get("length_mm", 0))
    width = float(measurement.get("width_mm", 0))

    if not (float(config["length_min"]) <= length <= float(config["length_max"])):
        reasons.append(f"length_out_of_tolerance({length:.2f}mm)")
    if not (float(config["width_min"]) <= width <= float(config["width_max"])):
        reasons.append(f"width_out_of_tolerance({width:.2f}mm)")

    black_spot_area = sum(d["area"] for d in defects if d["type"] == "black_spot")
    scratch_count = sum(1 for d in defects if d["type"] == "scratch")
    total_defect_area = sum(float(d["area"]) for d in defects)

    if black_spot_area > float(config.get("max_black_spot_area", 40)):
        reasons.append(f"black_spot_area_too_large({black_spot_area:.1f}px)")
    if scratch_count > int(config.get("max_scratch_count", 2)):
        reasons.append(f"too_many_scratches({scratch_count})")
    if total_defect_area > float(config.get("max_total_defect_area", 120)):
        reasons.append(f"total_defect_area_too_large({total_defect_area:.1f}px)")

    if anomaly_score is not None and anomaly_score > float(config.get("anomaly_score_threshold", 0.05)):
        reasons.append(f"anomaly_score_too_high({anomaly_score:.3f})")

    defect_summary = dict(Counter(d["type"] for d in defects))
    return {
        "result": "FAIL" if reasons else "PASS",
        "reason": "; ".join(reasons) if reasons else "within_tolerance",
        "defect_summary": defect_summary,
    }
