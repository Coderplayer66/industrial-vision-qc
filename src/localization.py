"""Dual-center concentric localization for circular metal castings.

Separately fits the recessed inner vane cavity center (cx_in, cy_in) and the raised
machined outer flange center (cx_out, cy_out) via iterative polar gradient harmonic
centering, eliminating 3D camera parallax between the cavity and flange surface.
"""

from __future__ import annotations

import cv2
import numpy as np


def _safe_warp_polar(gray: np.ndarray, center: tuple[float, float], max_r: int) -> np.ndarray:
    """Warp casting into linear polar coordinates (360 deg x max_r px) with edge clamping."""
    return cv2.warpPolar(
        gray,
        (max_r, 360),
        center,
        max_r,
        cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR,
    )


def locate_part(image: np.ndarray, preprocessed: dict[str, np.ndarray], config: dict) -> dict:
    """Locate inner vane cavity, inner shaft hub, and outer machined flange rim."""
    gray = preprocessed["gray"]
    blurred = preprocessed["blurred"]
    cavity_mask_raw = preprocessed["closed"]
    h, w = gray.shape[:2]

    min_cavity_area = float(config.get("min_cavity_area_px", 5000))
    contours, _ = cv2.findContours(cavity_mask_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_cav = None
    best_area = 0.0
    for candidate in contours:
        area = cv2.contourArea(candidate)
        if area < min_cavity_area:
            continue
        (x, y), _ = cv2.minEnclosingCircle(candidate)
        if abs(x - w / 2) < w * 0.30 and abs(y - h / 2) < h * 0.30 and area > best_area:
            best_cav = candidate
            best_area = area

    if best_cav is None:
        return {
            "found": False,
            "roi": image,
            "contour": None,
            "bbox": (0, 0, w, h),
            "mask": np.zeros((h, w), dtype=np.uint8),
            "flange_mask": np.zeros((h, w), dtype=np.uint8),
        }

    cav_hull = cv2.convexHull(best_cav)
    if len(cav_hull) >= 5:
        (cx_in, cy_in), (ma, MA), _ = cv2.fitEllipse(cav_hull)
        r_cav = 0.25 * (ma + MA)
    else:
        (cx_in, cy_in), r_cav = cv2.minEnclosingCircle(cav_hull)

    # Locate bright inner shaft hub ring inside cavity
    cav_fill = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(cav_fill, [cav_hull], -1, 255, -1)
    hub_bin = cv2.bitwise_and((blurred > 85).astype(np.uint8) * 255, cav_fill)
    hub_bin = cv2.morphologyEx(hub_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    hub_cnts, _ = cv2.findContours(hub_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    r_hub = r_cav * 0.45
    r_bore = r_hub * 0.72
    if hub_cnts:
        hc = max(hub_cnts, key=cv2.contourArea)
        if cv2.contourArea(hc) > 800 and len(hc) >= 5:
            (hcx, hcy), (hma, hMA), _ = cv2.fitEllipse(hc)
            if np.hypot(hcx - cx_in, hcy - cy_in) < 20:
                r_hub = 0.25 * (hma + hMA)
                r_bore = r_hub * 0.72

    # Iterative polar gradient 1st-harmonic centering for the outer machined rim
    cx_out, cy_out = float(cx_in), float(cy_in)
    thetas = np.deg2rad(np.arange(360))
    r_outer = int(round(r_cav * 1.72))
    max_r = max(int(min(cx_out, cy_out, w - cx_out, h - cy_out)), int(r_cav * 1.65))
    max_r = min(max_r, int(min(w, h) * 0.52))

    for _ in range(2):
        polar = _safe_warp_polar(gray, (cx_out, cy_out), max_r)
        p_blur = cv2.GaussianBlur(polar.astype(np.float32), (5, 5), 0)
        grad_r = np.abs(cv2.Sobel(p_blur, cv2.CV_32F, 1, 0, ksize=3))

        r_lo = int(r_cav * 1.52)
        r_hi = min(max_r - 3, int(r_cav * 1.92))
        if r_hi <= r_lo + 6:
            break
        r_outer = r_lo + int(np.argmax(np.median(grad_r[:, r_lo:r_hi], axis=0)))
        s_lo = max(r_lo, r_outer - 12)
        s_hi = min(max_r - 2, r_outer + 12)
        r_edge = np.clip(s_lo + np.argmax(grad_r[:, s_lo:s_hi], axis=1), 0, 255).astype(np.uint8)
        r_med = cv2.medianBlur(
            np.concatenate([r_edge[-15:], r_edge, r_edge[:15]]).reshape(-1, 1),
            15,
        ).ravel()[15:-15].astype(np.float32)

        dx = float(2.0 * np.mean(r_med * np.cos(thetas)))
        dy = float(2.0 * np.mean(r_med * np.sin(thetas)))
        cand_cx = cx_out + dx
        cand_cy = cy_out + dy
        if 0.3 < np.hypot(dx, dy) < 9.0 and np.hypot(cand_cx - cx_in, cand_cy - cy_in) <= 9.0:
            cx_out = cand_cx
            cy_out = cand_cy
            max_r = max(int(min(cx_out, cy_out, w - cx_out, h - cy_out)), int(r_cav * 1.65))
            max_r = min(max_r, int(min(w, h) * 0.52))
        else:
            break

    polar = _safe_warp_polar(gray, (cx_out, cy_out), max_r)
    p_blur = cv2.GaussianBlur(polar.astype(np.float32), (5, 5), 0)
    grad_r = np.abs(cv2.Sobel(p_blur, cv2.CV_32F, 1, 0, ksize=3))
    r_lo = int(r_cav * 1.52)
    r_hi = min(max_r - 3, int(r_cav * 1.92))
    if r_hi > r_lo + 6:
        r_outer = r_lo + int(np.argmax(np.median(grad_r[:, r_lo:r_hi], axis=0)))
    r_outer = min(r_outer, max_r - 2)

    # Build Cartesian part mask & parallax-safe machined flange annulus mask
    yy, xx = np.ogrid[:h, :w]
    dist_out = np.hypot(xx - cx_out, yy - cy_out)
    dist_in = np.hypot(xx - cx_in, yy - cy_in)

    flange_in_ratio = float(config.get("flange_inner_ratio", 1.18))
    flange_out_margin = float(config.get("flange_outer_margin_px", 6.0))

    part_mask = ((dist_out <= r_outer) & (dist_in >= r_cav)).astype(np.uint8) * 255
    flange_mask = ((dist_in >= r_cav * flange_in_ratio) & (dist_out <= r_outer - flange_out_margin)).astype(np.uint8) * 255

    # Synthetic circular outer contour for downstream geometry/visualization
    pts = np.stack(
        [cx_out + r_outer * np.cos(thetas), cy_out + r_outer * np.sin(thetas)],
        axis=1,
    ).astype(np.int32).reshape(-1, 1, 2)

    x0 = max(int(cx_out - r_outer), 0)
    y0 = max(int(cy_out - r_outer), 0)
    x1 = min(int(cx_out + r_outer), w)
    y1 = min(int(cy_out + r_outer), h)

    return {
        "found": True,
        "roi": image[y0:y1, x0:x1].copy(),
        "contour": pts,
        "cavity_contour": cav_hull,
        "bbox": (x0, y0, x1 - x0, y1 - y0),
        "mask": part_mask,
        "flange_mask": flange_mask,
        "center_out": (float(cx_out), float(cy_out)),
        "center_in": (float(cx_in), float(cy_in)),
        "r_outer_px": float(r_outer),
        "r_cavity_px": float(r_cav),
        "r_hub_px": float(r_hub),
        "r_bore_px": float(r_bore),
        "max_r_px": int(max_r),
        "polar": polar,
    }
