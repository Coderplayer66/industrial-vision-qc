"""Polar rotational-median AOI defect detection for real metal castings.

Unwraps circular impeller castings into polar coordinates (angle theta x radius r),
subtracts an outlier-clipped circular angular background along theta to remove
concentric lathe/machining marks and lighting gradients, and localizes:
  1. pinhole_blowhole: dark surface cavities/pinholes/shrinkage pits on the machined flange
  2. lip_cavity: dark pits or nicks along the inner machined step/groove
  3. rim_burr: protruding casting flash, burrs, edge chips, or high-frequency rim roughness
"""

from __future__ import annotations

import cv2
import numpy as np


def _angular_background(polar_f: np.ndarray, kernel_size: int = 35, clip_delta: float = 18.0) -> np.ndarray:
    """Two-pass outlier-clipped circular Gaussian background along angle axis (axis 0)."""
    k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    pad = k
    wrapped = np.vstack([polar_f[-pad:], polar_f, polar_f[:pad]])
    bg1 = cv2.GaussianBlur(wrapped, (1, max(k - 6, 11)), 0)[pad:-pad]
    cleaned = np.where(np.abs(bg1 - polar_f) > clip_delta, bg1, polar_f)
    wrapped2 = np.vstack([cleaned[-pad:], cleaned, cleaned[:pad]])
    return cv2.GaussianBlur(wrapped2, (1, k), 0)[pad:-pad]


def _polar_bbox_to_cartesian(
    rx: int,
    ry: int,
    rw: int,
    rh: int,
    r_offset: int,
    center: tuple[float, float],
    img_shape: tuple[int, int],
    pad_px: int = 6,
) -> tuple[int, int, int, int]:
    """Map a polar contour bounding box (r in [rx+r_offset, rx+rw+r_offset], theta in [ry, ry+rh]) to (x, y, w, h)."""
    h, w = img_shape
    cx, cy = center
    rs = np.linspace(rx + r_offset, rx + rw + r_offset, max(rw + 1, 3))
    ths = np.deg2rad(np.linspace(ry, ry + rh, max(rh + 1, 3)))
    rr, tt = np.meshgrid(rs, ths)
    xs = cx + rr * np.cos(tt)
    ys = cy + rr * np.sin(tt)
    x0 = max(int(np.floor(xs.min())) - pad_px, 0)
    y0 = max(int(np.floor(ys.min())) - pad_px, 0)
    x1 = min(int(np.ceil(xs.max())) + pad_px, w - 1)
    y1 = min(int(np.ceil(ys.max())) + pad_px, h - 1)
    return (x0, y0, max(x1 - x0, 8), max(y1 - y0, 8))


def detect_defects(
    image: np.ndarray,
    preprocessed: dict[str, np.ndarray],
    localization: dict,
    config: dict,
) -> tuple[list[dict], np.ndarray, dict[str, np.ndarray | float | int]]:
    """Detect real casting defects and return (defects, annotated_bgr, diagnostics)."""
    annotated = image.copy()
    if annotated.ndim == 2:
        annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

    h, w = annotated.shape[:2]
    if not localization.get("found", False):
        return [], annotated, {
            "polar_vis": np.zeros((360, 256, 3), dtype=np.uint8),
            "residual_vis": np.zeros((360, 256, 3), dtype=np.uint8),
            "pit_peak": 0.0,
            "lip_peak": 0.0,
            "rim_area_px": 0.0,
            "rim_roughness_px": 0,
        }

    gray = preprocessed["gray"]
    cx_out, cy_out = localization["center_out"]
    cx_in, cy_in = localization["center_in"]
    r_outer = int(round(localization["r_outer_px"]))
    r_cav = float(localization["r_cavity_px"])
    max_r = int(localization["max_r_px"])
    polar = localization["polar"]
    p_f = polar.astype(np.float32)

    ang_k = int(config.get("angular_bg_kernel", 35))
    clip_delta = float(config.get("angular_clip_delta", 18.0))
    ang_bg = _angular_background(p_f, kernel_size=ang_k, clip_delta=clip_delta)
    dark_res = ang_bg - p_f
    abs_res = np.abs(dark_res)

    # Parallax-safe machined flange mask in polar coordinates
    thetas = np.deg2rad(np.arange(360))
    rr_grid = np.arange(max_r, dtype=np.float32)[None, :]
    xx_p = cx_out + rr_grid * np.cos(thetas)[:, None]
    yy_p = cy_out + rr_grid * np.sin(thetas)[:, None]
    dist_in = np.hypot(xx_p - cx_in, yy_p - cy_in)

    flange_in_ratio = float(config.get("flange_inner_ratio", 1.18))
    flange_out_margin = float(config.get("flange_outer_margin_px", 6.0))
    flange_mask_polar = (dist_in >= r_cav * flange_in_ratio) & (rr_grid <= r_outer - flange_out_margin)

    defects: list[dict] = []

    # 1. Surface pinhole / blowhole / shrinkage pit detector (outer machined flange)
    pit_res_th = float(config.get("pit_residual_threshold", 28.0))
    pit_min_area = float(config.get("pit_min_area_px", 4.0))
    pit_peak_fail = float(config.get("pit_peak_fail_threshold", 68.0))

    flange_dark = np.where(flange_mask_polar, dark_res, 0.0)
    pit_bin = cv2.morphologyEx((flange_dark > pit_res_th).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    pcnts, _ = cv2.findContours(pit_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pit_peak_max = 0.0
    for pc in pcnts:
        area = float(cv2.contourArea(pc))
        if area < pit_min_area:
            continue
        blob_mask = np.zeros_like(pit_bin)
        cv2.drawContours(blob_mask, [pc], -1, 255, -1)
        peak = float(np.max(flange_dark[blob_mask > 0]))
        pit_peak_max = max(pit_peak_max, peak)
        if peak >= pit_peak_fail:
            rx, ry, rw, rh = cv2.boundingRect(pc)
            bbox = _polar_bbox_to_cartesian(rx, ry, rw, rh, 0, (cx_out, cy_out), (h, w))
            defects.append({
                "type": "pinhole_blowhole",
                "bbox": bbox,
                "area": round(area, 1),
                "score": round(peak, 1),
            })

    # 2. Inner machined groove / lip pit detector (centered on inner cavity center)
    lip_res_th = float(config.get("lip_residual_threshold", 35.0))
    lip_min_area = float(config.get("lip_min_area_px", 5.0))
    lip_peak_fail = float(config.get("lip_peak_fail_threshold", 78.0))

    r_in_max = min(int(min(cx_in, cy_in, w - cx_in, h - cy_in)), int(r_cav * 1.32))
    r_in_max = max(r_in_max, int(r_cav * 1.25))
    polar_in = cv2.warpPolar(
        gray, (r_in_max, 360), (cx_in, cy_in), r_in_max, cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR
    ).astype(np.float32)
    pi_bg = _angular_background(polar_in, kernel_size=21, clip_delta=20.0)
    lip_lo = int(r_cav * 1.07)
    lip_hi = min(r_in_max, int(r_cav * 1.24))
    lip_peak_max = 0.0
    if lip_hi > lip_lo + 2:
        lip_dark = pi_bg[:, lip_lo:lip_hi] - polar_in[:, lip_lo:lip_hi]
        lip_bin = cv2.morphologyEx((lip_dark > lip_res_th).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        lcnts, _ = cv2.findContours(lip_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for lc in lcnts:
            area = float(cv2.contourArea(lc))
            if area < lip_min_area:
                continue
            blob_mask = np.zeros_like(lip_bin)
            cv2.drawContours(blob_mask, [lc], -1, 255, -1)
            peak = float(np.max(lip_dark[blob_mask > 0]))
            lip_peak_max = max(lip_peak_max, peak)
            if peak >= lip_peak_fail:
                rx, ry, rw, rh = cv2.boundingRect(lc)
                bbox = _polar_bbox_to_cartesian(rx, ry, rw, rh, lip_lo, (cx_in, cy_in), (h, w))
                defects.append({
                    "type": "lip_cavity",
                    "bbox": bbox,
                    "area": round(area, 1),
                    "score": round(peak, 1),
                })

    # 3. Outer rim burr / flash / edge chip detector
    rim_res_th = float(config.get("rim_residual_threshold", 34.0))
    rim_min_blob = float(config.get("rim_min_blob_area_px", 6.0))
    rim_total_fail = float(config.get("rim_total_area_fail_px", 15.0))
    rim_grad_th = float(config.get("rim_gradient_threshold", 95.0))
    rim_rough_fail = int(config.get("rim_roughness_fail_pixels", 110))

    rim_lo = max(10, min(r_outer - 5, max_r - 2))
    rim_hi = min(max_r, r_outer + 18)
    rim_blobs = []
    rim_total_area = 0.0
    rim_abs = np.zeros((360, max(rim_hi - rim_lo, 1)), dtype=np.float32)
    if rim_hi > rim_lo + 1:
        rim_abs = abs_res[:, rim_lo:rim_hi]
        rim_bin = cv2.morphologyEx((rim_abs > rim_res_th).astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        rcnts, _ = cv2.findContours(rim_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for rc in rcnts:
            area = float(cv2.contourArea(rc))
            if area >= rim_min_blob:
                rim_total_area += area
                rim_blobs.append((area, rc))

    grad_theta = np.abs(cv2.Sobel(p_f, cv2.CV_32F, 0, 1, ksize=3))
    halo_lo = max(10, min(r_outer - 3, max_r - 2))
    halo_hi = min(max_r, r_outer + 16)
    halo_grad = grad_theta[:, halo_lo:halo_hi] if halo_hi > halo_lo else np.zeros((360, 1), dtype=np.float32)
    rim_roughness_px = int(np.sum(halo_grad > rim_grad_th))

    if rim_total_area >= rim_total_fail or rim_roughness_px >= rim_rough_fail:
        rim_blobs.sort(key=lambda pair: pair[0], reverse=True)
        for area, rc in rim_blobs[:6]:
            rx, ry, rw, rh = cv2.boundingRect(rc)
            bbox = _polar_bbox_to_cartesian(rx, ry, rw, rh, rim_lo, (cx_out, cy_out), (h, w), pad_px=4)
            defects.append({
                "type": "rim_burr",
                "bbox": bbox,
                "area": round(area, 1),
                "score": round(rim_total_area, 1),
            })
        if not rim_blobs and rim_roughness_px >= rim_rough_fail:
            # Highlight peak angular roughness location on rim
            peak_th = int(np.argmax(np.sum(halo_grad > rim_grad_th, axis=1)))
            bbox = _polar_bbox_to_cartesian(0, max(peak_th - 10, 0), 12, 20, halo_lo, (cx_out, cy_out), (h, w), pad_px=4)
            defects.append({
                "type": "rim_burr",
                "bbox": bbox,
                "area": float(rim_roughness_px),
                "score": float(rim_roughness_px),
            })

    # Draw subtle inspection overlay & defect boxes on real casting image
    cv2.circle(annotated, (int(round(cx_out)), int(round(cy_out))), r_outer, (255, 200, 0), 1, cv2.LINE_AA)
    cv2.circle(annotated, (int(round(cx_in)), int(round(cy_in))), int(round(r_cav * flange_in_ratio)), (200, 180, 0), 1, cv2.LINE_AA)

    colors = {
        "pinhole_blowhole": (0, 0, 255),
        "lip_cavity": (0, 140, 255),
        "rim_burr": (255, 60, 180),
    }
    labels = {
        "pinhole_blowhole": "pinhole",
        "lip_cavity": "lip_pit",
        "rim_burr": "rim_burr",
    }
    for defect in defects:
        x, y, bw, bh = defect["bbox"]
        col = colors.get(defect["type"], (0, 0, 255))
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), col, 2)
        cv2.putText(
            annotated,
            labels.get(defect["type"], defect["type"]),
            (x, max(y - 6, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            col,
            1,
            cv2.LINE_AA,
        )

    # Diagnostic visualizations (resized cleanly to 512x384 / 4:3 for showcase & Streamlit)
    polar_vis = cv2.cvtColor(polar, cv2.COLOR_GRAY2BGR)
    cv2.line(polar_vis, (r_outer, 0), (r_outer, 359), (0, 220, 255), 2)
    cv2.line(polar_vis, (int(r_cav * flange_in_ratio), 0), (int(r_cav * flange_in_ratio), 359), (0, 220, 120), 2)

    combined_res = np.zeros_like(abs_res)
    combined_res = np.where(flange_mask_polar, np.clip(dark_res, 0, 255), 0.0)
    combined_res[:, rim_lo:rim_hi] = np.maximum(combined_res[:, rim_lo:rim_hi], rim_abs)
    res_norm = np.clip(combined_res * 2.4, 0, 255).astype(np.uint8)
    residual_vis = cv2.applyColorMap(res_norm, cv2.COLORMAP_INFERNO)

    diagnostics = {
        "polar_vis": polar_vis,
        "residual_vis": residual_vis,
        "pit_peak": round(pit_peak_max, 4),
        "lip_peak": round(lip_peak_max, 4),
        "rim_area_px": round(rim_total_area, 4),
        "rim_roughness_px": rim_roughness_px,
    }
    return defects, annotated, diagnostics
