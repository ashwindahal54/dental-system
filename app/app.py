"""Streamlit demo for the dental OPG detection + classification stack."""

from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from src.utils.common import load_config, repo_root

st.set_page_config(page_title="Dental OPG Assistant", page_icon="🦷", layout="wide")
st.title("Dental OPG Assistant")
st.caption("Research prototype — not a medical device. Do not use for clinical diagnosis.")

cfg = load_config(repo_root() / "configs" / "inference.yaml")
api_url = str(cfg["api_url"]).rstrip("/")

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Detection confidence", 0.0, 1.0, 0.25, 0.05)
    iou = st.slider("Detection IoU (NMS)", 0.0, 1.0, 0.5, 0.05)
    st.markdown(
        f"**Detector:** `{cfg['detection_weights']}`  \n"
        f"**Classifier:** `{cfg['classification_weights']}`"
    )
    st.info("Start the API first with `python -m uvicorn api.main:app`.")

tab_predict, tab_data, tab_reports = st.tabs(["Predict", "Data & splits", "Reports"])


def call_api(payload: bytes, filename: str) -> dict[str, object] | None:
    try:
        response = requests.post(
            f"{api_url}/predict",
            files={"file": (filename, payload, "image/jpeg")},
            params={"conf": conf, "iou": iou, "annotated": True},
            timeout=180,
        )
    except requests.RequestException as exc:
        st.error(f"API unavailable at {api_url}: {exc}")
        return None
    if response.status_code != 200:
        st.error(f"API error {response.status_code}: {response.text}")
        return None
    return response.json()


def show_result(result: dict[str, object]) -> None:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Image with detections")
        encoded = result.get("annotated_image")
        if encoded:
            st.image(base64.b64decode(encoded), use_container_width=True)
        else:
            st.info("No overlay returned.")
    with col2:
        st.subheader("Multi-label classification")
        probabilities = result.get("classification", {})
        st.bar_chart(pd.Series(probabilities, name="probability"))
        st.write("Predicted classes:", ", ".join(result.get("predicted_classes", [])) or "none")
        st.subheader("Detections")
        st.dataframe(pd.DataFrame(result.get("detections", [])), use_container_width=True)
        for warning in result.get("warnings", []):
            st.warning(warning)


with tab_predict:
    uploaded = st.file_uploader("Upload an OPG image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
    sample_dir = repo_root() / "data" / "processed" / "yolo" / "test" / "images"
    samples = sorted(sample_dir.glob("*.jpg"))[:8] if sample_dir.exists() else []
    selected = st.selectbox("Or try a held-out test image", ["none"] + [p.name for p in samples])
    source: tuple[bytes, str] | None = None
    if uploaded is not None:
        source = (uploaded.getvalue(), uploaded.name)
    elif selected != "none":
        path: Path = sample_dir / selected
        source = (path.read_bytes(), path.name)
    if source and st.button("Run inference", type="primary"):
        with st.spinner("Running detector and classifier..."):
            result = call_api(*source)
        if result:
            show_result(result)

with tab_data:
    st.subheader("Group-based split")
    try:
        summary = pd.read_csv(repo_root() / "data" / "splits" / "split_summary.csv")
        st.dataframe(summary, use_container_width=True)
        st.caption("Detection counts exclude BDC-BDR; classification counts keep all duplicate copies.")
    except FileNotFoundError:
        st.info("Run Phase 2 to generate split manifests.")
    st.subheader("Raw material")
    st.markdown(
        "- Classification: 465 JPGs in 5 folders, 230 unique decoded OPGs.\n"
        "- Detection: 604 augmented image/label pairs; original JSON labels are missing.\n"
        "- BDC-BDR (540 boxes) was removed; all source stems stay in one split."
    )

with tab_reports:
    for label, relative in [
        ("Data audit", "reports/data_audit.md"),
        ("Preprocessing", "reports/phase2_preprocessing.md"),
        ("Detection", "reports/detection/detection_comparison.md"),
        ("Classification", "reports/classification/classification_comparison.md"),
    ]:
        path = repo_root() / relative
        with st.expander(label):
            if path.exists():
                st.markdown(path.read_text(encoding="utf-8"))
            else:
                st.info(f"Missing: {relative}")
    st.caption("Visual checks: reports/figures/conflicting_groups.png and yolo_boxes_verified.png.")
