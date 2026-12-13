from __future__ import annotations

import base64
import io
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
import torch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
from torchvision import transforms

# The cloud entrypoint is in /cloud; the shared project modules and assets
# remain in the repository root.
PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from radiasense_core import (
    AUDIT_FILE,
    CHESTMNIST_LABELS,
    ChestMNISTViT,
    append_audit_event,
    predict_chestmnist,
    read_dicom_image,
)

MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"
MRI_MODEL_PATH = MODEL_DIR / "radiasense_resnet18.pth"
XRAY_MODEL_PATH = MODEL_DIR / "radiasense_xray_resnet18.pth"
VIT_MODEL_PATH = MODEL_DIR / "radiasense_chestmnist_vit.pth"
MRI_METRICS_PATH = OUTPUT_DIR / "metrics.json"
XRAY_METRICS_PATH = OUTPUT_DIR / "xray_metrics.json"
VIT_METRICS_PATH = OUTPUT_DIR / "chestmnist_metrics.json"
MAX_IMAGE_SIZE = 10 * 1024 * 1024
DEVICE = torch.device("cpu")

st.set_page_config(
    page_title="RadiaSense | Explainable Imaging Assistant",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #071421; color: #e8f1fa; }
    [data-testid="stSidebar"] { background: #0b1c2b; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: #10263a; border: 1px solid #24445f;
        padding: 14px; border-radius: 10px;
    }
    div[data-testid="stAlert"] { border-radius: 10px; }
    .radia-subtitle { color: #a9c2d8; font-size: 1rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🩻 RadiaSense")
st.markdown(
    '<p class="radia-subtitle">Explainable Diagnostic Imaging Assistant · '
    'ResNet18 · Vision Transformer · DICOM · Grad-CAM</p>',
    unsafe_allow_html=True,
)
st.warning(
    "**Research and educational prototype only.** Outputs are model predictions, "
    "not a medical diagnosis or a radiologist report. Do not use this application "
    "to make clinical decisions. All findings require review by a qualified "
    "medical professional."
)

# ---------------------------------------------------------------------
# MODEL LOADING — cached independently and loaded only when needed
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading brain MRI model…")
def load_mri_model():
    if not MRI_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing model checkpoint: {MRI_MODEL_PATH.name}")
    checkpoint = torch.load(
        MRI_MODEL_PATH, map_location=DEVICE, weights_only=True
    )
    class_names = checkpoint.get("class_names")
    if not class_names:
        raise ValueError("MRI checkpoint does not contain class_names.")
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()
    preprocessing = transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    return model, list(class_names), preprocessing


@st.cache_resource(show_spinner="Loading chest X-ray model…")
def load_xray_model():
    if not XRAY_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing model checkpoint: {XRAY_MODEL_PATH.name}")
    state = torch.load(
        XRAY_MODEL_PATH, map_location=DEVICE, weights_only=True
    )
    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(state)
    model.to(DEVICE).eval()
    return model, ["Normal", "Pneumonia"]


@st.cache_resource(show_spinner="Loading ChestMNIST Vision Transformer…")
def load_vit_model():
    if not VIT_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Missing model checkpoint: {VIT_MODEL_PATH.name}")
    checkpoint = torch.load(
        VIT_MODEL_PATH, map_location=DEVICE, weights_only=True
    )
    labels = checkpoint.get("labels", CHESTMNIST_LABELS)
    if list(labels) != CHESTMNIST_LABELS:
        raise ValueError("ViT checkpoint labels do not match ChestMNIST label order.")
    thresholds = [float(x) for x in checkpoint["thresholds"]]
    if len(thresholds) != 14:
        raise ValueError("ViT checkpoint must contain 14 thresholds.")
    model = ChestMNISTViT(
        image_size=int(checkpoint["image_size"]),
        patch_size=int(checkpoint["patch_size"]),
        embed_dim=int(checkpoint["embed_dim"]),
        num_heads=int(checkpoint["heads"]),
        depth=int(checkpoint["depth"]),
        num_classes=14,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE).eval()
    return model, thresholds


# ---------------------------------------------------------------------
# COMMON IMAGE / DICOM HANDLING
# ---------------------------------------------------------------------

def read_upload(uploaded_file, expected_modality):
    raw = uploaded_file.getvalue()
    if not raw:
        raise ValueError("The uploaded file is empty.")
    if len(raw) > MAX_IMAGE_SIZE:
        raise ValueError("Maximum upload size is 10 MB.")
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".dcm"}:
        raise ValueError("Supported formats: JPG, JPEG, PNG and DICOM (.dcm).")

    if suffix == ".dcm":
        image, metadata = read_dicom_image(raw, frame_index=0)
        modality = str(metadata.get("modality", "UNKNOWN")).upper()
        allowed = {"MR"} if expected_modality == "MR" else {"CR", "DX", "DR"}
        if modality not in allowed:
            raise ValueError(
                f"DICOM modality '{modality}' is not valid for this section. "
                f"Expected: {', '.join(sorted(allowed))}."
            )
        source_format = "DICOM"
    else:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        metadata = {
            "modality": expected_modality,
            "rows": image.height,
            "columns": image.width,
            "source_format": "IMAGE",
        }
        source_format = "IMAGE"
    return raw, image, metadata, source_format


def image_tensor_for_xray(image):
    grayscale = image.convert("L").resize(
        (160, 160), Image.Resampling.BILINEAR
    )
    array = np.asarray(grayscale, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).unsqueeze(0).repeat(3, 1, 1).unsqueeze(0)
    return tensor.to(DEVICE)


def gradcam_for_mri(model, image_tensor, predicted_index):
    activations, gradients = [], []
    target_layer = model.layer4[-1].conv2

    def forward_hook(_module, _inputs, output):
        activations.append(output)

    def backward_hook(_module, _grad_input, grad_output):
        gradients.append(grad_output[0])

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)
    try:
        model.zero_grad(set_to_none=True)
        output = model(image_tensor)
        output[0, predicted_index].backward()
        weights = gradients[0].mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * activations[0]).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=(160, 160), mode="bilinear", align_corners=False
        ).squeeze().detach().cpu().numpy()
        cam -= cam.min()
        cam /= cam.max() + 1e-8
        return cam
    finally:
        fh.remove()
        bh.remove()


def overlay_gradcam(image, heatmap):
    original = np.asarray(
        image.convert("RGB").resize((160, 160)), dtype=np.float32
    ) / 255.0
    red = heatmap
    green = np.clip(1.5 - np.abs(4 * heatmap - 2), 0, 1)
    blue = 1 - heatmap
    colored = np.stack([red, green, blue], axis=-1)
    overlay = np.clip(0.55 * original + 0.45 * colored, 0, 1)
    return Image.fromarray((overlay * 255).astype(np.uint8))


def log_event(**kwargs):
    try:
        append_audit_event(**kwargs)
    except Exception:
        # A failed audit write should not expose raw exception data to the UI.
        st.warning("The prediction completed, but its audit event could not be saved.")


def show_scores(scores, heading="Class probability scores"):
    st.subheader(heading)
    frame = pd.DataFrame(
        [{"Class": name, "Score (%)": float(value)} for name, value in scores.items()]
    ).sort_values("Score (%)", ascending=False)
    st.dataframe(frame, use_container_width=True, hide_index=True)
    st.bar_chart(frame.set_index("Class"))


def report_download(report):
    content = "\n".join(f"{key.replace('_', ' ').title()}: {value}" for key, value in report.items())
    st.download_button(
        "⬇️ Download analysis summary",
        data=content.encode("utf-8"),
        file_name=f"radiasense_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain",
    )


def load_json(path):
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


# ---------------------------------------------------------------------
# SIDEBAR — deployment and model status
# ---------------------------------------------------------------------

with st.sidebar:
    st.header("Project status")
    st.caption("Inference runs locally within this Streamlit app.")
    st.write("**Compute device:** CPU")
    st.write("**MRI checkpoint:**", "Available" if MRI_MODEL_PATH.is_file() else "Missing")
    st.write("**X-ray checkpoint:**", "Available" if XRAY_MODEL_PATH.is_file() else "Missing")
    st.write("**ViT checkpoint:**", "Available" if VIT_MODEL_PATH.is_file() else "Missing")
    st.divider()
    st.subheader("Supported inputs")
    st.write("JPG · JPEG · PNG · DICOM")
    st.caption("Maximum upload: 10 MB")
    st.caption("DICOM patient-identifying metadata is not displayed or written to the audit log.")

tabs = st.tabs([
    "🧠 Brain MRI",
    "🫁 Chest X-ray",
    "🔬 14-label ViT",
    "📊 Model Performance",
    "🧾 Audit History",
])

# ---------------------------------------------------------------------
# TAB 1 — MRI RESNET18 + GRAD-CAM
# ---------------------------------------------------------------------

with tabs[0]:
    st.header("Brain MRI Classification")
    st.write("ResNet18 classification with a Grad-CAM visual explanation.")
    uploaded = st.file_uploader(
        "Upload a brain MRI image or MR DICOM file",
        type=["jpg", "jpeg", "png", "dcm"],
        key="mri_upload",
    )
    if uploaded:
        try:
            _, image, metadata, source = read_upload(uploaded, "MR")
            left, right = st.columns(2)
            with left:
                st.image(image, caption="Uploaded MRI", use_container_width=True)
            with right:
                st.caption("Image metadata (technical fields only)")
                st.json(metadata)
            if st.button("Analyze brain MRI", type="primary", key="run_mri"):
                started = time.perf_counter()
                request_id = uuid.uuid4().hex
                try:
                    model, class_names, preprocess = load_mri_model()
                    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        logits = model(tensor)
                        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
                    index = int(np.argmax(probabilities))
                    scores = {
                        name: round(float(probabilities[i]) * 100, 2)
                        for i, name in enumerate(class_names)
                    }
                    confidence = float(probabilities[index]) * 100
                    heatmap = gradcam_for_mri(model, tensor, index)
                    overlay = overlay_gradcam(image, heatmap)
                    elapsed = (time.perf_counter() - started) * 1000
                    prediction = class_names[index]
                    log_event(
                        modality="MRI",
                        source_format=source,
                        model_name="RadiaSense MRI ResNet18",
                        prediction=prediction,
                        confidence_percent=confidence,
                        label_scores=scores,
                        status="SUCCESS",
                        processing_time_ms=elapsed,
                        request_id=request_id,
                    )
                    st.session_state["mri_result"] = {
                        "prediction": prediction,
                        "confidence": confidence,
                        "scores": scores,
                        "overlay": overlay,
                        "elapsed": elapsed,
                        "filename": uploaded.name,
                        "request_id": request_id,
                    }
                except Exception as exc:
                    log_event(
                        modality="MRI", source_format=source,
                        model_name="RadiaSense MRI ResNet18",
                        status="ERROR", processing_time_ms=(time.perf_counter() - started) * 1000,
                        error_type=type(exc).__name__, request_id=request_id,
                    )
                    st.error(f"MRI analysis failed ({type(exc).__name__}). Check that the model checkpoint is valid.")
        except Exception as exc:
            st.error(f"Could not read this image ({type(exc).__name__}): {exc}")

    result = st.session_state.get("mri_result")
    if result:
        st.divider()
        st.subheader("Analysis result")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted category", result["prediction"])
        c2.metric("Model confidence", f'{result["confidence"]:.2f}%')
        c3.metric("Inference time", f'{result["elapsed"]:.1f} ms')
        original_col, cam_col = st.columns(2)
        with original_col:
            st.image(image if uploaded else result["overlay"], caption="Input image", use_container_width=True)
        with cam_col:
            st.image(result["overlay"], caption="Grad-CAM overlay", use_container_width=True)
        show_scores(result["scores"])
        if result["confidence"] >= 90:
            confidence_level = "High model confidence"
        elif result["confidence"] >= 70:
            confidence_level = "Moderate model confidence"
        else:
            confidence_level = "Low model confidence"
        report = {
            "Report title": "RadiaSense Brain MRI Model Summary",
            "Modality": "Brain MRI",
            "Model": "ResNet18",
            "Predicted category": result["prediction"],
            "Model confidence": f'{result["confidence"]:.2f}%',
            "Confidence interpretation": confidence_level,
            "Observation": (
                f"The model assigned the highest class score to {result['prediction']}. "
                "This is a model classification output, not a confirmed clinical finding."
            ),
            "Request ID": result["request_id"],
            "Disclaimer": "Educational model output only; requires qualified radiologist review.",
        }
        st.subheader("Structured model summary")
        for key, value in report.items():
            st.write(f"**{key}:** {value}")
        report_download(report)

# ---------------------------------------------------------------------
# TAB 2 — CHEST X-RAY RESNET18
# ---------------------------------------------------------------------

with tabs[1]:
    st.header("Chest X-ray Classification")
    st.write("Binary ResNet18 classification: Normal or Pneumonia.")
    uploaded = st.file_uploader(
        "Upload a chest X-ray image or CR/DX/DR DICOM file",
        type=["jpg", "jpeg", "png", "dcm"],
        key="xray_upload",
    )
    if uploaded:
        try:
            _, image, metadata, source = read_upload(uploaded, "XR")
            left, right = st.columns([1, 1])
            with left:
                st.image(image, caption="Uploaded chest X-ray", use_container_width=True)
            with right:
                st.caption("Image metadata (technical fields only)")
                st.json(metadata)
            if st.button("Analyze chest X-ray", type="primary", key="run_xray"):
                started = time.perf_counter()
                request_id = uuid.uuid4().hex
                try:
                    model, class_names = load_xray_model()
                    tensor = image_tensor_for_xray(image)
                    with torch.no_grad():
                        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
                    index = int(np.argmax(probabilities))
                    scores = {
                        name: round(float(probabilities[i]) * 100, 2)
                        for i, name in enumerate(class_names)
                    }
                    elapsed = (time.perf_counter() - started) * 1000
                    prediction = class_names[index]
                    confidence = float(probabilities[index]) * 100
                    log_event(
                        modality="Chest X-ray", source_format=source,
                        model_name="RadiaSense X-ray ResNet18",
                        prediction=prediction, confidence_percent=confidence,
                        label_scores=scores, status="SUCCESS",
                        processing_time_ms=elapsed, request_id=request_id,
                    )
                    st.session_state["xray_result"] = {
                        "prediction": prediction, "confidence": confidence,
                        "scores": scores, "elapsed": elapsed,
                        "request_id": request_id,
                    }
                except Exception as exc:
                    log_event(
                        modality="Chest X-ray", source_format=source,
                        model_name="RadiaSense X-ray ResNet18", status="ERROR",
                        processing_time_ms=(time.perf_counter() - started) * 1000,
                        error_type=type(exc).__name__, request_id=request_id,
                    )
                    st.error(f"X-ray analysis failed ({type(exc).__name__}). Check the checkpoint.")
        except Exception as exc:
            st.error(f"Could not read this image ({type(exc).__name__}): {exc}")

    result = st.session_state.get("xray_result")
    if result:
        st.divider()
        c1, c2 = st.columns(2)
        c1.metric("Predicted category", result["prediction"])
        c2.metric("Model confidence", f'{result["confidence"]:.2f}%')
        st.metric("Inference time", f'{result["elapsed"]:.1f} ms')
        show_scores(result["scores"])
        st.info("A model prediction does not confirm or exclude pneumonia. Clinical interpretation requires a qualified professional.")

# ---------------------------------------------------------------------
# TAB 3 — CHESTMNIST VIT MULTI-LABEL
# ---------------------------------------------------------------------

with tabs[2]:
    st.header("ChestMNIST 14-label Analysis")
    st.write(
        "Vision Transformer with 14 independent output probabilities. "
        "Each label is evaluated against its checkpoint-specific threshold."
    )
    uploaded = st.file_uploader(
        "Upload a chest X-ray image or CR/DX/DR DICOM file",
        type=["jpg", "jpeg", "png", "dcm"],
        key="vit_upload",
    )
    if uploaded:
        try:
            _, image, metadata, source = read_upload(uploaded, "XR")
            left, right = st.columns([1, 1])
            with left:
                st.image(image, caption="Uploaded chest X-ray", use_container_width=True)
            with right:
                st.caption("Image metadata (technical fields only)")
                st.json(metadata)
            if st.button("Run 14-label analysis", type="primary", key="run_vit"):
                started = time.perf_counter()
                request_id = uuid.uuid4().hex
                try:
                    model, thresholds = load_vit_model()
                    result = predict_chestmnist(model, image, thresholds, device="cpu")
                    elapsed = (time.perf_counter() - started) * 1000
                    result["processing_time_ms"] = round(elapsed, 2)
                    result["request_id"] = request_id
                    log_event(
                        modality="Chest X-ray / ChestMNIST",
                        source_format=source,
                        model_name="RadiaSense ChestMNIST ViT",
                        prediction=", ".join(result["predicted_labels"]) or "No labels above threshold",
                        confidence_percent=None,
                        label_scores=result["class_scores"],
                        status="SUCCESS",
                        processing_time_ms=elapsed,
                        request_id=request_id,
                    )
                    st.session_state["vit_result"] = result
                except Exception as exc:
                    log_event(
                        modality="Chest X-ray / ChestMNIST",
                        source_format=source,
                        model_name="RadiaSense ChestMNIST ViT",
                        status="ERROR",
                        processing_time_ms=(time.perf_counter() - started) * 1000,
                        error_type=type(exc).__name__,
                        request_id=request_id,
                    )
                    st.error(f"ViT analysis failed ({type(exc).__name__}). Check the checkpoint.")
        except Exception as exc:
            st.error(f"Could not read this image ({type(exc).__name__}): {exc}")

    result = st.session_state.get("vit_result")
    if result:
        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Labels above threshold", result["positive_label_count"])
        c2.metric("Total labels", 14)
        c3.metric("Inference time", f'{result["processing_time_ms"]:.1f} ms')
        st.subheader("Predicted labels")
        if result["predicted_labels"]:
            st.write(", ".join(result["predicted_labels"]))
        else:
            st.info("No label probability crossed its configured classification threshold.")
        show_scores(result["class_scores"], "All 14 independent label scores")
        st.caption(
            "These scores are independent sigmoid probabilities, not mutually exclusive "
            "classes. A score is not a diagnosis."
        )

# ---------------------------------------------------------------------
# TAB 4 — MODEL PERFORMANCE
# ---------------------------------------------------------------------

with tabs[3]:
    st.header("Model Performance")
    st.caption(
        "Metrics are read from the training/evaluation JSON files included in the repository. "
        "They describe offline evaluation and are not live clinical performance guarantees."
    )

    metric_sources = [
        ("Brain MRI · ResNet18", MRI_METRICS_PATH),
        ("Chest X-ray · ResNet18", XRAY_METRICS_PATH),
        ("ChestMNIST · Vision Transformer", VIT_METRICS_PATH),
    ]

    def flatten_metrics(obj, prefix=""):
        rows = []
        if isinstance(obj, dict):
            for key, value in obj.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                if isinstance(value, (dict, list)):
                    rows.extend(flatten_metrics(value, path))
                elif isinstance(value, (str, int, float, bool)) or value is None:
                    rows.append({"Metric": path, "Value": value})
        elif isinstance(obj, list):
            for index, value in enumerate(obj):
                rows.extend(flatten_metrics(value, f"{prefix}[{index}]"))
        return rows

    for title, path in metric_sources:
        with st.expander(title, expanded=True):
            data = load_json(path)
            if data is None:
                st.info(f"Metrics file is unavailable: {path.name}")
            else:
                rows = flatten_metrics(data)
                if rows:
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                else:
                    st.json(data)

    st.info(
        "MRI multi-class, X-ray binary, and ChestMNIST multi-label metrics represent "
        "different tasks and should not be compared as if they were the same benchmark."
    )

# ---------------------------------------------------------------------
# TAB 5 — UNIFIED AUDIT HISTORY
# ---------------------------------------------------------------------

with tabs[4]:
    st.header("Privacy-conscious Audit History")
    st.write(
        "The audit log stores technical request details and model outputs. "
        "Patient names, patient IDs, dates of birth, accession numbers, and image data "
        "are not included by the shared audit logger."
    )
    if AUDIT_FILE.is_file():
        try:
            audit = pd.read_csv(AUDIT_FILE)
            st.metric("Recorded events", len(audit))
            if not audit.empty:
                preferred = [
                    "timestamp_utc", "request_id", "modality", "source_format",
                    "model_name", "prediction", "confidence_percent", "status",
                    "processing_time_ms", "error_type",
                ]
                visible = [column for column in preferred if column in audit.columns]
                st.dataframe(
                    audit[visible].tail(500).iloc[::-1],
                    use_container_width=True,
                    hide_index=True,
                )
                st.download_button(
                    "⬇️ Download audit CSV",
                    data=audit.to_csv(index=False).encode("utf-8"),
                    file_name="radiasense_audit_history.csv",
                    mime="text/csv",
                )
            else:
                st.info("No audit events have been recorded yet.")
        except Exception as exc:
            st.error(f"Unable to read audit history ({type(exc).__name__}).")
    else:
        st.info("No audit history exists yet. Run an analysis to create the log.")

st.divider()
st.caption(
    "RadiaSense · ResNet18 · Vision Transformer · DICOM · Grad-CAM · "
    "Privacy-conscious Audit Logging · Research/Education Only"
)
