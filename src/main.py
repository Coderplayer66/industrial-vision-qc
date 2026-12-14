"""Batch inspection entry point for the industrial vision QC prototype."""

from __future__ import annotations

from pathlib import Path

import cv2
import yaml

from src.decision import make_decision
from src.defect_detection import detect_defects
from src.localization import locate_part
from src.measurement import measure_part
from src.preprocess import preprocess_image
from src.report import build_report_row, write_report


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
TEST_DIR = PROJECT_ROOT / "data" / "test"
OUTPUT_IMAGE_DIR = PROJECT_ROOT / "outputs" / "images"
OUTPUT_REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    with config_path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def inspect_image(image_path: Path, config: dict, output_dir: Path = OUTPUT_IMAGE_DIR) -> dict:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    preprocessed = preprocess_image(image, config)
    localization = locate_part(image, preprocessed, config)
    measurement = measure_part(localization, config)
    defects, annotated = detect_defects(image, preprocessed, localization, config)
    decision = make_decision(measurement, defects, config)

    status_color = (0, 180, 0) if decision["result"] == "PASS" else (0, 0, 255)
    cv2.putText(annotated, decision["result"], (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_path.stem}_result.png"
    cv2.imwrite(str(output_path), annotated)

    try:
        rel_output_path = str(output_path.relative_to(PROJECT_ROOT))
    except ValueError:
        rel_output_path = str(output_path)

    return {
        "image_name": image_path.name,
        "preprocessed": preprocessed,
        "localization": localization,
        "measurement": measurement,
        "defects": defects,
        "decision": decision,
        "annotated_image": annotated,
        "output_image_path": rel_output_path,
    }


def batch_inspect(test_dir: Path = TEST_DIR, config_path: Path = CONFIG_PATH) -> Path:
    config = load_config(config_path)
    image_paths = sorted(
        path for path in test_dir.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    if not image_paths:
        raise RuntimeError(f"No test images found in {test_dir}. Run: python -m src.synthetic_data")

    rows = []
    for image_path in image_paths:
        result = inspect_image(image_path, config)
        rows.append(
            build_report_row(
                result["image_name"],
                result["measurement"],
                result["defects"],
                result["decision"],
                result["output_image_path"],
            )
        )

    report_path = OUTPUT_REPORT_DIR / "inspection_report.csv"
    write_report(rows, report_path)
    return report_path


if __name__ == "__main__":
    report = batch_inspect()
    print(f"Inspection complete. Report: {report}")
