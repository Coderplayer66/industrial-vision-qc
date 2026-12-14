"""Streamlit app for the industrial vision QC prototype."""

from __future__ import annotations

import io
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


def inspect_uploaded_image(image, image_name: str, config: dict) -> dict:
    preprocessed = preprocess_image(image, config)
    localization = locate_part(image, preprocessed, config)
    measurement = measure_part(localization, config)
    defects, annotated = detect_defects(image, preprocessed, localization, config)
    decision = make_decision(measurement, defects, config)

    status_color = (0, 180, 0) if decision["result"] == "PASS" else (0, 0, 255)
    cv2.putText(annotated, decision["result"], (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)

    row = build_report_row(image_name, measurement, defects, decision, "streamlit_uploaded_image")
    return {
        "preprocessed": preprocessed,
        "measurement": measurement,
        "defects": defects,
        "decision": decision,
        "annotated": annotated,
        "report_row": row,
    }


def main() -> None:
    st.set_page_config(page_title="Industrial Vision QC", layout="wide")
    st.title("OpenCV Industrial Vision Inspection Prototype")
    st.caption("PC-local smart manufacturing quality inspection demo")

    config = load_config()
    uploaded_file = st.file_uploader("Upload a part image", type=["png", "jpg", "jpeg", "bmp"])
    if uploaded_file is None:
        st.info("Upload one image, or generate samples with `python -m src.synthetic_data` and select an image from `data/test`.")
        return

    image_name, image = decode_upload(uploaded_file)
    if image is None:
        st.error("Could not decode the uploaded image.")
        return

    result = inspect_uploaded_image(image, image_name, config)
    decision = result["decision"]

    top_left, top_right = st.columns([1, 1])
    with top_left:
        st.subheader("Original Image")
        st.image(cvt_for_streamlit(image), use_container_width=True)
    with top_right:
        st.subheader("Annotated Result")
        st.image(cvt_for_streamlit(result["annotated"]), use_container_width=True)

    status = decision["result"]
    if status == "PASS":
        st.success(f"PASS: {decision['reason']}")
    else:
        st.error(f"FAIL: {decision['reason']}")

    prep_cols = st.columns(4)
    for column, key in zip(prep_cols, ["gray", "binary", "edges", "closed"]):
        with column:
            st.caption(key)
            st.image(result["preprocessed"][key], use_container_width=True)

    measure_col, defect_col = st.columns([1, 1])
    with measure_col:
        st.subheader("Measurements")
        st.dataframe(pd.DataFrame([result["measurement"]]), use_container_width=True)
    with defect_col:
        st.subheader("Defects")
        if result["defects"]:
            st.dataframe(pd.DataFrame(result["defects"]), use_container_width=True)
        else:
            st.write("No defects detected.")

    report_df = pd.DataFrame([result["report_row"]])
    csv_bytes = report_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Result CSV",
        data=csv_bytes,
        file_name=f"{Path(image_name).stem}_inspection.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
