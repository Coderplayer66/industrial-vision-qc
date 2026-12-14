"""Streamlit app for real metal casting quality inspection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from src.decision import make_decision
from src.defect_detection import detect_defects
from src.localization import locate_part
from src.measurement import measure_part
from src.preprocess import preprocess_image
from src.report import build_report_row


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
SAMPLE_DIR = PROJECT_ROOT / "data" / "test"


@st.cache_data
def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def decode_upload(uploaded_file) -> tuple[str, object]:
    file_bytes = uploaded_file.getvalue()
    image = cv2.imdecode(np.frombuffer(file_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    return uploaded_file.name, image


def cvt_for_streamlit(image):
    if len(image.shape) == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def inspect_loaded_image(image, image_name: str, config: dict) -> dict:
    preprocessed = preprocess_image(image, config)
    localization = locate_part(image, preprocessed, config)
    measurement = measure_part(localization, config)
    defects, annotated, diagnostics = detect_defects(image, preprocessed, localization, config)
    decision = make_decision(measurement, defects, config, diagnostics)

    status_color = (0, 175, 0) if decision["result"] == "PASS" else (0, 0, 235)
    cv2.putText(annotated, decision["result"], (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1, status_color, 3, cv2.LINE_AA)

    row = build_report_row(image_name, measurement, defects, decision, "streamlit_uploaded_image", diagnostics)
    return {
        "preprocessed": preprocessed,
        "measurement": measurement,
        "defects": defects,
        "diagnostics": diagnostics,
        "decision": decision,
        "annotated": annotated,
        "report_row": row,
    }


def main() -> None:
    st.set_page_config(page_title="Industrial Vision QC — Real Metal Castings", layout="wide")
    st.title("OpenCV Industrial Vision QC — Real Metal Castings")
    st.caption("Rule-based polar rotational-median AOI for submersible pump impeller castings (zero neural weights)")

    config = load_config()
    sample_files = sorted(SAMPLE_DIR.glob("*.jpeg")) if SAMPLE_DIR.exists() else []

    src_col1, src_col2 = st.columns([1, 1])
    with src_col1:
        uploaded_file = st.file_uploader("Upload a real casting image (512x512 top-view)", type=["png", "jpg", "jpeg", "bmp"])
    with src_col2:
        selected_sample = st.selectbox(
            "Or inspect a built-in real casting sample from data/test/",
            options=["(None)"] + [p.name for p in sample_files],
        )

    if uploaded_file is not None:
        image_name, image = decode_upload(uploaded_file)
    elif selected_sample != "(None)":
        sample_path = SAMPLE_DIR / selected_sample
        image_name = sample_path.name
        image = cv2.imread(str(sample_path))
    else:
        st.info("Upload a casting photograph or choose one of the 60 real casting samples from `data/test/`.")
        return

    if image is None:
        st.error("Could not decode the selected image.")
        return

    result = inspect_loaded_image(image, image_name, config)
    decision = result["decision"]

    top_left, top_right = st.columns([1, 1])
    with top_left:
        st.subheader("Original Real Casting")
        st.image(cvt_for_streamlit(image), use_container_width=True)
    with top_right:
        st.subheader("AOI Annotated Result")
        st.image(cvt_for_streamlit(result["annotated"]), use_container_width=True)

    if decision["result"] == "PASS":
        st.success(f"PASS: {decision['reason']}")
    else:
        st.error(f"FAIL: {decision['reason']}")

    st.subheader("Intermediate OpenCV AOI Stages")
    stage_cols = st.columns(4)
    stages = [
        ("CLAHE Normalized", result["preprocessed"]["clahe"]),
        ("Inner Cavity Mask", result["preprocessed"]["closed"]),
        ("Polar Unwrap (θ × r)", cvt_for_streamlit(result["diagnostics"]["polar_vis"])),
        ("Rotational Residual Heatmap", cvt_for_streamlit(result["diagnostics"]["residual_vis"])),
    ]
    for col, (label, img) in zip(stage_cols, stages):
        with col:
            st.caption(label)
            st.image(img, use_container_width=True)

    measure_col, defect_col = st.columns([1, 1])
    with measure_col:
        st.subheader("Concentric Metrology")
        st.dataframe(pd.DataFrame([result["measurement"]]), use_container_width=True)
    with defect_col:
        st.subheader("Detected Defects")
        if result["defects"]:
            st.dataframe(pd.DataFrame(result["defects"]), use_container_width=True)
        else:
            st.write("No defects detected.")

    report_df = pd.DataFrame([result["report_row"]])
    st.download_button(
        "Download Result CSV",
        data=report_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{Path(image_name).stem}_inspection.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
