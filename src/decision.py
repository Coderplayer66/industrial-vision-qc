"""PASS / FAIL decision rules for real metal casting inspection."""

from __future__ import annotations

from collections import Counter


def make_decision(
    measurement: dict,
    defects: list[dict],
    config: dict,
    diagnostics: dict | None = None,
) -> dict:
    """Evaluate dimensional bounds and polar AOI defect findings against YAML rules."""
    reasons: list[str] = []

    outer_d = float(measurement.get("outer_diameter_mm", 0.0))
    cav_d = float(measurement.get("cavity_diameter_mm", 0.0))

    if outer_d <= 0.0:
        reasons.append("part_not_localized")
    else:
        if not (float(config.get("outer_diameter_min_mm", 75.0)) <= outer_d <= float(config.get("outer_diameter_max_mm", 122.0))):
            reasons.append(f"outer_diameter_out_of_tolerance({outer_d:.1f}mm)")
        if not (float(config.get("cavity_diameter_min_mm", 45.0)) <= cav_d <= float(config.get("cavity_diameter_max_mm", 82.0))):
            reasons.append(f"cavity_diameter_out_of_tolerance({cav_d:.1f}mm)")

    counts = Counter(d["type"] for d in defects)
    if counts.get("pinhole_blowhole", 0) > 0:
        peak = diagnostics.get("pit_peak", 0.0) if diagnostics else max(d["score"] for d in defects if d["type"] == "pinhole_blowhole")
        reasons.append(f"pinhole_blowhole(n={counts['pinhole_blowhole']},peak={peak:.1f})")
    if counts.get("lip_cavity", 0) > 0:
        peak = diagnostics.get("lip_peak", 0.0) if diagnostics else max(d["score"] for d in defects if d["type"] == "lip_cavity")
        reasons.append(f"lip_cavity(n={counts['lip_cavity']},peak={peak:.1f})")
    if counts.get("rim_burr", 0) > 0:
        rim_a = diagnostics.get("rim_area_px", 0.0) if diagnostics else 0.0
        rough = diagnostics.get("rim_roughness_px", 0) if diagnostics else 0
        reasons.append(f"rim_burr_or_roughness(area={rim_a:.1f}px,grad={rough})")

    return {
        "result": "FAIL" if reasons else "PASS",
        "reason": "; ".join(reasons) if reasons else "within_tolerance",
        "defect_summary": dict(counts),
    }
