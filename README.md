# OpenCV-based Industrial Vision Inspection Prototype (`industrial-vision-qc`)

**Project Page:** https://coderplayer66.github.io/industrial-vision-qc/  
**Main Portfolio:** https://coderplayer66.github.io/hk-web3-portfolio/

A PC-local machine vision quality inspection prototype for synthetic inspection images. It simulates an end-to-end industrial inspection station without physical cameras or proprietary factory datasets.

## What it does

- **Modular OpenCV Inspection Pipeline:** Grayscale + Gaussian blur -> Binary thresholding & Canny + `5x5` morphological open/close -> Largest-contour part localization (`minAreaRect`) -> Pixel-to-millimeter measurement (`length_mm`, `width_mm`, `area_mm2`, inner-hole detection) -> Rule-based defect detection -> YAML-configured `PASS / FAIL` decision -> Annotated PNG + structured CSV report.
- **24-Sample Test Evaluation:** Generated 48 synthetic images (24 `PASS`, 24 `FAIL`) across 3 part types (metal plates, washers, PCBs) and ran batch inspection across the 24-image held-out test set in `outputs/reports/inspection_report.csv`, achieving **24/24 (12/12 PASS, 12/12 FAIL, 0 FP, 0 FN)** on synthetic fixed-distance data, with documented subtype overlap nuances (`stain` and cross-hole `scratch` bounding-box edge cases).
- **Interactive Streamlit app:** Upload a part image to inspect intermediate preprocessing masks (`gray`, `binary`, `edges`, `closed`), geometry measurements, bounding-box defect tables, and download single-row CSV results.

## Pipeline

```text
Image Input
  -> Preprocess (Grayscale, Gaussian Blur, Threshold 220, Canny 50/150, 5x5 Morph Open/Close)
  -> Part Localization (Contour Area >= 10,000 px, minAreaRect)
  -> Measurement (10.0 px/mm calibration -> L/W/Area/Holes)
  -> Defect Detection (Black Spot < 70, Scratch HoughLinesP + Aspect Ratio, Edge Missing Convex Hull)
  -> PASS / FAIL Decision (config/config.yaml)
  -> Annotated Image + CSV Report
```

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Generate synthetic dataset (data/normal, data/defective, data/test, data/labels.csv)
python -m src.synthetic_data

# 2. Run batch inspection (outputs/images/*_result.png & outputs/reports/inspection_report.csv)
python -m src.main

# 3. Launch interactive Streamlit demo
streamlit run app.py

# 4. Run unit tests
python -m unittest discover -s tests -v
```

> Heavy generated PNG folders (`data/normal/`, `data/defective/`, `data/test/`, `outputs/images/`) are excluded from git via `.gitignore`; curated before/after pairs live in `docs/assets/` for the GitHub Pages site, and full local batches regenerate via `python -m src.synthetic_data && python -m src.main`.
