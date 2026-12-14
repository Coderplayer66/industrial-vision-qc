"""Generate synthetic industrial part images for the OpenCV QC demo."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
IMAGE_SIZE = (480, 640, 3)


def ensure_dirs() -> None:
    for folder in ["normal", "defective", "test"]:
        (DATA_DIR / folder).mkdir(parents=True, exist_ok=True)


def add_sensor_noise(image: np.ndarray, sigma: float = 4.0) -> np.ndarray:
    noise = np.random.normal(0, sigma, image.shape).astype(np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def draw_metal_plate(defective: bool = False) -> tuple[np.ndarray, list[str]]:
    image = np.full(IMAGE_SIZE, 245, dtype=np.uint8)
    defects: list[str] = []

    x, y = 120 + random.randint(-10, 10), 140 + random.randint(-8, 8)
    w, h = 420 + random.randint(-12, 12), 260 + random.randint(-10, 10)
    cv2.rectangle(image, (x, y), (x + w, y + h), (178, 184, 188), -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), (110, 115, 120), 3)

    for cx, cy in [(x + 90, y + 70), (x + w - 90, y + 70), (x + 90, y + h - 70), (x + w - 90, y + h - 70)]:
        cv2.circle(image, (cx, cy), 28, (245, 245, 245), -1)
        cv2.circle(image, (cx, cy), 28, (105, 110, 115), 2)

    if defective:
        defect_type = random.choice(["black_spot", "scratch", "edge_chip", "stain"])
        defects.append(defect_type)
        if defect_type == "black_spot":
            for _ in range(random.randint(2, 5)):
                center = (random.randint(x + 60, x + w - 60), random.randint(y + 50, y + h - 50))
                cv2.circle(image, center, random.randint(5, 13), (25, 25, 25), -1)
        elif defect_type == "scratch":
            for _ in range(random.randint(1, 3)):
                p1 = (random.randint(x + 50, x + w - 150), random.randint(y + 50, y + h - 50))
                p2 = (p1[0] + random.randint(100, 210), p1[1] + random.randint(-25, 25))
                cv2.line(image, p1, p2, (35, 35, 35), random.randint(2, 4))
        elif defect_type == "edge_chip":
            chip = np.array(
                [[x + w - 40, y + 15], [x + w + 4, y + 40], [x + w - 8, y + 95], [x + w - 45, y + 70]],
                dtype=np.int32,
            )
            cv2.fillPoly(image, [chip], (245, 245, 245))
        else:
            overlay = image.copy()
            cv2.ellipse(
                overlay,
                (x + w // 2, y + h // 2),
                (80, 35),
                random.randint(-20, 20),
                0,
                360,
                (90, 90, 90),
                -1,
            )
            image = cv2.addWeighted(overlay, 0.25, image, 0.75, 0)

    return add_sensor_noise(image), defects


def draw_washer(defective: bool = False) -> tuple[np.ndarray, list[str]]:
    image = np.full(IMAGE_SIZE, 245, dtype=np.uint8)
    defects: list[str] = []
    center = (320 + random.randint(-8, 8), 240 + random.randint(-8, 8))
    outer_r = 145 + random.randint(-5, 5)
    inner_r = 58 + random.randint(-4, 4)

    cv2.circle(image, center, outer_r, (175, 181, 185), -1)
    cv2.circle(image, center, outer_r, (105, 110, 115), 3)
    cv2.circle(image, center, inner_r, (245, 245, 245), -1)
    cv2.circle(image, center, inner_r, (105, 110, 115), 2)

    if defective:
        defect_type = random.choice(["black_spot", "scratch", "edge_chip"])
        defects.append(defect_type)
        if defect_type == "black_spot":
            for _ in range(random.randint(2, 4)):
                angle = random.uniform(0, 2 * np.pi)
                radius = random.randint(inner_r + 20, outer_r - 25)
                pt = (int(center[0] + np.cos(angle) * radius), int(center[1] + np.sin(angle) * radius))
                cv2.circle(image, pt, random.randint(5, 12), (25, 25, 25), -1)
        elif defect_type == "scratch":
            cv2.line(image, (center[0] - 115, center[1] - 35), (center[0] + 120, center[1] + 40), (30, 30, 30), 3)
        else:
            cv2.ellipse(image, (center[0] + outer_r - 8, center[1] - 20), (42, 28), 25, 0, 360, (245, 245, 245), -1)

    return add_sensor_noise(image), defects


def draw_pcb(defective: bool = False) -> tuple[np.ndarray, list[str]]:
    image = np.full(IMAGE_SIZE, 245, dtype=np.uint8)
    defects: list[str] = []
    x, y, w, h = 135, 115, 370, 270

    cv2.rectangle(image, (x, y), (x + w, y + h), (55, 145, 95), -1)
    cv2.rectangle(image, (x, y), (x + w, y + h), (35, 95, 60), 3)
    for row in range(4):
        for col in range(5):
            pad_x = x + 55 + col * 65
            pad_y = y + 45 + row * 52
            cv2.rectangle(image, (pad_x, pad_y), (pad_x + 28, pad_y + 16), (205, 178, 85), -1)
    for _ in range(12):
        p1 = (random.randint(x + 35, x + w - 35), random.randint(y + 35, y + h - 35))
        p2 = (random.randint(x + 35, x + w - 35), random.randint(y + 35, y + h - 35))
        cv2.line(image, p1, p2, (82, 175, 118), 1)

    if defective:
        defect_type = random.choice(["black_spot", "scratch", "stain"])
        defects.append(defect_type)
        if defect_type == "black_spot":
            cv2.circle(image, (random.randint(x + 50, x + w - 50), random.randint(y + 45, y + h - 45)), 15, (15, 15, 15), -1)
        elif defect_type == "scratch":
            cv2.line(image, (x + 55, y + h - 65), (x + w - 55, y + 55), (20, 20, 20), 4)
        else:
            cv2.ellipse(image, (x + 230, y + 150), (70, 45), -15, 0, 360, (40, 85, 55), -1)

    return add_sensor_noise(image), defects


def create_sample(index: int, defective: bool) -> tuple[np.ndarray, str, str]:
    generator = random.choice([draw_metal_plate, draw_washer, draw_pcb])
    image, defects = generator(defective=defective)
    label = "FAIL" if defective else "PASS"
    defect_name = defects[0] if defects else "none"
    file_name = f"{label.lower()}_{index:03d}_{defect_name}.png"
    return image, file_name, label


def generate_dataset(normal_count: int = 24, defective_count: int = 24) -> Path:
    ensure_dirs()
    rows: list[dict[str, str]] = []

    for index in range(normal_count):
        image, file_name, label = create_sample(index, defective=False)
        for folder in ["normal", "test"] if index < normal_count // 2 else ["normal"]:
            cv2.imwrite(str(DATA_DIR / folder / file_name), image)
        rows.append({"image_name": file_name, "label": label})

    for index in range(defective_count):
        image, file_name, label = create_sample(index, defective=True)
        for folder in ["defective", "test"] if index < defective_count // 2 else ["defective"]:
            cv2.imwrite(str(DATA_DIR / folder / file_name), image)
        rows.append({"image_name": file_name, "label": label})

    labels_path = DATA_DIR / "labels.csv"
    with labels_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["image_name", "label"])
        writer.writeheader()
        writer.writerows(rows)
    return labels_path


if __name__ == "__main__":
    random.seed(7)
    np.random.seed(7)
    labels = generate_dataset()
    print(f"Synthetic dataset generated. Labels: {labels}")
