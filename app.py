"""Streamlit demo for the NeuroScan CCT classifier."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

from attention import attention_rollout
from data import eval_tf, preprocess
from model import build_model
from ui_helpers import (
    create_attention_figure,
    create_scores_figure,
    is_no_tumor_class,
)


PROJECT_DIR = Path(__file__).resolve().parent
FROZEN_DIR = PROJECT_DIR / "runs" / "final_frozen"
FROZEN_CHECKPOINT = FROZEN_DIR / "best.pt"
FROZEN_CONFIG = FROZEN_DIR / "config.json"
MANIFEST_PATH = PROJECT_DIR / "artifacts" / "attention_rollout_final" / "manifest.json"
CLASS_NAMES = ["Glioma", "Meningioma", "No tumor", "Pituitary"]


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@st.cache_resource(show_spinner="Loading the trained CCT model…")
def load_classifier(checkpoint_path=FROZEN_CHECKPOINT, config_path=FROZEN_CONFIG):
    checkpoint_path = Path(checkpoint_path)
    config_path = Path(config_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Training configuration not found: {config_path}")

    config = json.loads(config_path.read_text())
    device = pick_device()
    model = build_model(
        preset=config.get("preset", "medium"),
        img_size=int(config["img_size"]),
        num_classes=len(CLASS_NAMES),
        dropout=float(config.get("dropout", 0.1)),
        attention_dropout=0.1,
        stochastic_depth=float(config.get("stoch_depth", 0.1)),
    )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = payload["model"] if "model" in payload else payload
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, device, config


def run_classification(source_image, model, device, config):
    """Execute classification pipeline and return processed image, scores, prediction and heatmap."""
    processed = preprocess(
        source_image,
        size=int(config["img_size"]),
        clahe=not bool(config.get("no_clahe", False)),
    )
    tensor = eval_tf()(processed).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        scores = torch.softmax(logits, dim=1)[0].cpu().numpy()
    predicted_index = int(scores.argmax())
    predicted_class = CLASS_NAMES[predicted_index]
    pred_score = float(scores[predicted_index])
    heatmap = attention_rollout(model, tensor)
    return processed, scores, predicted_class, pred_score, heatmap


def overlay_figure(image, heatmap):
    """Retained for backward compatibility with existing tests."""
    gray = np.asarray(image.convert("L"))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(gray, cmap="gray")
    ax.imshow(heatmap, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    return fig


# 1. Page Configuration (First Streamlit Call)
st.set_page_config(page_title="NeuroScan", layout="wide")

# 2. Title & Subtitle
st.title("NeuroScan")
st.markdown("#### Transformer Based Brain Tumor Classification")

# 3. Always-visible Disclaimer Banner
st.info("Academic project only, NOT intended for clinical use or diagnosis")

# 4. Intro Description (Verbatim text block 2)
st.write(
    "Upload a brain MRI image to view the model's predicted class, class scores across all four "
    "categories, and an attention rollout visualization. Attention rollout visualizes attention flow "
    "across transformer layers and is not a causal explanation, tumor localization, or clinical interpretation."
)

# 6. Session State Initialization
if "selected_gallery_idx" not in st.session_state:
    st.session_state["selected_gallery_idx"] = None

# Load manifest for example gallery if present
manifest_items = []
if MANIFEST_PATH.is_file():
    try:
        raw_manifest = json.loads(MANIFEST_PATH.read_text())
        manifest_items = [item for item in raw_manifest if Path(item.get("image_path", "")).is_file()]
    except Exception:
        manifest_items = []

# 7. Input Section: File Uploader
upload = st.file_uploader("Choose an MRI image", type=["png", "jpg", "jpeg", "bmp"])

# Example Gallery (Shown below uploader)
if manifest_items:
    st.subheader("Try a validation example")
    # Clear button if gallery example selected
    if st.session_state["selected_gallery_idx"] is not None and upload is None:
        if st.button("Clear example"):
            st.session_state["selected_gallery_idx"] = None
            st.rerun()

    # Display gallery in two rows of four columns
    for row_idx in range(0, min(8, len(manifest_items)), 4):
        cols = st.columns(4)
        for col_idx in range(4):
            item_idx = row_idx + col_idx
            if item_idx < len(manifest_items):
                item = manifest_items[item_idx]
                with cols[col_idx]:
                    try:
                        thumb = Image.open(item["image_path"]).convert("RGB")
                        st.image(thumb, use_container_width=True)
                        st.caption(f"Validation image · true label: {item['true_class']}")
                        if st.button("Classify this", key=f"btn_gallery_{item_idx}"):
                            st.session_state["selected_gallery_idx"] = item_idx
                            st.rerun()
                    except Exception:
                        pass

# 8. Determine Active Image (Upload takes priority over gallery selection)
source_image = None
is_gallery = False
gallery_true_class = None

if upload is not None:
    try:
        source_image = Image.open(upload)
        source_image.verify()
        upload.seek(0)
        source_image = Image.open(upload).convert("RGB")
        if source_image.width == 0 or source_image.height == 0:
            raise ValueError("Image has zero width or height.")
    except Exception as img_err:
        st.error(f"Unsupported or corrupt image upload: {img_err}. Please upload a valid PNG, JPG, or BMP brain MRI image.")
        st.stop()
elif st.session_state["selected_gallery_idx"] is not None:
    sel_idx = st.session_state["selected_gallery_idx"]
    if 0 <= sel_idx < len(manifest_items):
        item = manifest_items[sel_idx]
        try:
            source_image = Image.open(item["image_path"]).convert("RGB")
            is_gallery = True
            gallery_true_class = item["true_class"]
        except Exception as err:
            st.error(f"Could not load selected validation example: {err}")
            st.session_state["selected_gallery_idx"] = None

# 9. Results Section
if source_image is not None:
    try:
        model, device, config = load_classifier()
        processed, scores, predicted_class, pred_score, heatmap = run_classification(
            source_image, model, device, config
        )

        st.divider()

        # Result Card
        with st.container(border=True):
            r_col1, r_col2 = st.columns([1.6, 1.0])
            with r_col1:
                st.markdown(f"### Predicted class: **{predicted_class}**")
                if is_gallery:
                    st.markdown(f"Source: validation example · true label (from dataset): **{gallery_true_class}**")
            with r_col2:
                st.metric("Model confidence", f"{pred_score * 100:.1f}%")
                st.progress(min(max(float(pred_score), 0.0), 1.0))
            st.caption("Model scores are raw softmax outputs and are not calibrated probabilities.")

        # Three-Panel View
        panels = st.columns(3)
        with panels[0]:
            st.image(source_image, caption="Uploaded scan", use_container_width=True)
        with panels[1]:
            st.image(processed, caption="Model input (preprocessed, 128x128)", use_container_width=True)
        with panels[2]:
            draw_outline = not is_no_tumor_class(predicted_class)
            fig, _ = create_attention_figure(processed, heatmap, draw_outline=draw_outline)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.caption("Highest model attention")

        # Class Scores
        st.subheader("Model scores across all classes")
        fig_scores = create_scores_figure(CLASS_NAMES, scores)
        st.pyplot(fig_scores, use_container_width=True)
        plt.close(fig_scores)

        for name, score in zip(CLASS_NAMES, scores):
            st.write(f"- **{name}:** {score * 100:.2f}%")
        st.caption("Scores are model outputs and are not calibrated probabilities. Not for clinical use or diagnosis.")

    except Exception as exc:
        st.error(f"Inference error: {exc}")
