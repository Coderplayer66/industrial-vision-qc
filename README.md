# Industrial Vision QC — Real Metal Casting AOI Prototype

A PC-local, **rule-based computer vision** Automated Optical Inspection (AOI) pipeline built with Python, OpenCV, NumPy, Pandas, PyYAML, and Streamlit for **real factory submersible pump impeller metal castings** (512×512 top-view photographs).

- **Live Showcase (GitHub Pages):** https://coderplayer66.github.io/industrial-vision-qc/
- **Zero Deep Learning Weights:** Pure classical OpenCV metrology and defect localization running at **~12.4 ms/image (~80 FPS on CPU)**.

## Inspection Pipeline

1. **Illumination Normalization (`src/preprocess.py`):** CLAHE contrast normalization, Gaussian denoising, Canny edge extraction, and morphological segmentation of the dark recessed impeller vane cavity.
2. **Dual-Center Parallax-Corrected Localization (`src/localization.py`):** Separately fits the recessed inner cavity ellipse `(cx_in, cy_in, r_cav)` and refines the raised machined flange circle `(cx_out, cy_out, r_outer)` via 2-iteration polar radial-gradient 1st-harmonic centering, eliminating 3D camera parallax between the cavity and flange face.
3. **Concentric Metrology (`src/measurement.py`):** Measures outer flange diameter, inner cavity diameter, shaft bore diameter, flange surface area, and dual-center concentricity offset in millimeters (`config/config.yaml`).
4. **Polar Rotational-Median Defect Detection (`src/defect_detection.py`):** Unwraps the casting into linear polar coordinates `(θ × r)` and subtracts an outlier-clipped circular angular background along `θ`. Because concentric CNC/lathe tool marks and radial lighting gradients are rotationally uniform, only true localized casting defects remain:
   - `pinhole_blowhole`: Dark blowholes, pinholes, and shrinkage cavities on the machined outer flange.
   - `lip_cavity`: Pits and nicks along the inner machined step/groove.
   - `rim_burr`: Protruding casting flash, edge chips, and high-frequency angular rim roughness (`|dI/dθ|`).
5. **YAML Decision Gate & Audit Export (`src/decision.py`, `src/report.py`):** Applies configurable tolerance and defect thresholds to output `PASS`/`FAIL` verdicts, color-coded bounding-box overlays, and structured CSV audit reports.

## Out-of-Sample Benchmark on Real Castings

Evaluated on **Pilot Technocast** real submersible pump impeller castings (`casting_512x512`, raw `512×512` top-view photos; see [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md)). Thresholds in `config/config.yaml` were calibrated on the first 500 images (`250 ok_front` + `250 def_front`) and evaluated strictly out-of-sample on the remaining **800 unseen castings**:

| Split | Images | Accuracy | Precision | Recall | F1-Score | Confusion Matrix (TP / TN / FP / FN) | Avg Latency |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| **Full Held-Out Set** (`outputs/reports/full_heldout_benchmark.json`) | 800 (269 OK / 531 DEF) | **86.88%** | **89.30%** | **91.15%** | **90.21%** | 484 / 211 / 58 / 47 | 12.4 ms |
| **Committed Repo Test Split** (`data/test/`, stride-sampled) | 60 (30 OK / 30 DEF) | **76.7%** | **73.5%** | **83.3%** | **78.1%** | 25 / 21 / 9 / 5 | 12.4 ms |

### Honest Classical-CV Boundaries
- **Strengths:** Fast (~80 FPS CPU), fully interpretable pixel-level defect localization on blowholes, pinholes, lip pits, and rim burrs/flash under both bright-white and medium-grey factory tabletops.
- **Limitations:** Subtle micro-scuffs and hairline marks near lathe-chatter noise floor cause false negatives (~8.8% FN on the 800-image held-out set), while heavy machining chatter or sharp directional rim shadows occasionally trigger false positives (~21.6% FPR on `ok_front`). In production AOI, this classical pipeline acts as the deterministic metrology + gross-defect stage paired with a lightweight anomaly/CNN second-stage classifier.

## Quick Start

```bash
pip install -r requirements.txt

# 1. Batch-inspect the 60 committed real castings & write outputs/reports/inspection_report.csv
python -m src.main

# 2. Launch interactive Streamlit inspection UI (supports upload or built-in real samples)
streamlit run app.py

# 3. Run automated unit tests (7 tests on real casting fixtures)
python -m unittest discover -s tests -v

# 4. Rebuild static GitHub Pages showcase (docs/index.html)
python build_site.py
```

## Attribution
Real metal casting images are sourced from **Casting Product Image Data for Quality Inspection** (Pilot Technocast / Ravirajsinh Dabhi, Kaggle) for non-commercial research and portfolio benchmarking. See [`data/ATTRIBUTION.md`](data/ATTRIBUTION.md).
