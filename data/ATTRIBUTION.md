# Dataset Attribution

The real metal casting photographs in `data/test/` (60 held-out samples: 30 `ok_front`, 30 `def_front`) and the 800-image held-out evaluation benchmark are sourced from the **Casting Product Image Data for Quality Inspection** dataset:

- **Manufacturer / Origin:** Pilot Technocast (Rajkot, India) — top-view factory captures of submersible pump impeller metal castings (`casting_512x512`, raw `512x512` grayscale images).
- **Author / Publisher:** Ravirajsinh Dabhi
- **Primary Source:** https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product
- **Usage Scope:** Non-commercial engineering research, algorithm benchmarking, and technical portfolio demonstration.

## Split Protocol
To prevent threshold leakage on the 1,300 raw `512x512` images (`519 ok_front` + `781 def_front`):
- **Development set (first 500 sorted images):** `250 ok_front` + `250 def_front` used to calibrate physical threshold constants in `config/config.yaml`.
- **Held-out evaluation set (remaining 800 unseen images):** `269 ok_front` + `531 def_front` evaluated strictly out-of-sample (`outputs/reports/full_heldout_benchmark.json`).
- **Committed repository test pack (`data/test/`, 60 images):** Deterministically stride-sampled (`30 ok_front` + `30 def_front`) from the 800-image held-out set with zero manual cherry-picking so anyone cloning the repository can reproduce `python -m src.main` out of the box.
