import base64
import io
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
import requests
import streamlit as st
from PIL import Image


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

API_BASE = "https://radiasense-api.onrender.com"
PREDICT_URL = f"{API_BASE}/predict"
XRAY_PREDICT_URL = f"{API_BASE}/predict-xray"
MULTILABEL_PREDICT_URL = f"{API_BASE}/predict-multilabel"

HEALTH_URL = f"{API_BASE}/health"
METRICS_URL = f"{API_BASE}/metrics"
XRAY_METRICS_URL = f"{API_BASE}/xray-metrics"
MULTILABEL_METRICS_URL = f"{API_BASE}/chestmnist-metrics"
AUDIT_URL = f"{API_BASE}/audit"

MAX_IMAGE_SIZE = 10 * 1024 * 1024
SUPPORTED_TYPES = ["jpg", "jpeg", "png", "dcm"]

st.set_page_config(
    page_title="RadiaSense | Imaging Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# 2. SESSION STATE
# ==========================================================

DEFAULT_STATE = {
    "mri_result": None,
    "mri_filename": None,
    "mri_preview": None,
    "xray_result": None,
    "xray_filename": None,
    "xray_preview": None,
    "multilabel_result": None,
    "multilabel_filename": None,
    "multilabel_preview": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ==========================================================
# 3. INTERFACE DESIGN
# ==========================================================

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #071525, #10243c);
        color: #edf5ff;
    }
    h1, h2, h3, h4 {
        color: #75d5ff !important;
    }
    .stApp p, .stApp label {
        color: #edf5ff;
    }
    section[data-testid="stSidebar"] {
        background-color: #0b1c30;
    }
    section[data-testid="stSidebar"] * {
        color: #edf5ff !important;
    }
    div[data-testid="stMetric"] {
        background-color: #172d46;
        border: 1px solid #47708f;
        padding: 14px;
        border-radius: 12px;
    }
    div[data-testid="stMetric"] label {
        color: #d5e7f7 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #75d5ff !important;
        font-weight: 700;
    }
    div[data-testid="stAlert"],
    div[data-testid="stAlert"] > div {
        background-color: #17334d !important;
        border: 1px solid #47708f !important;
        border-radius: 10px !important;
    }
    div[data-testid="stAlert"] *,
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
        opacity: 1 !important;
    }
    section[data-testid="stFileUploaderDropzone"] {
        background-color: #f1f5f9 !important;
        border: 2px dashed #7292ad !important;
        border-radius: 12px;
    }
    section[data-testid="stFileUploaderDropzone"] * {
        color: #18334d !important;
    }
    section[data-testid="stFileUploaderDropzone"] button {
        background-color: #dceaf7 !important;
        color: #153957 !important;
        border: 1px solid #7292ad !important;
    }
    .stButton button, .stDownloadButton button {
        border-radius: 9px;
        font-weight: 600;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #47708f;
        border-radius: 8px;
    }
    .stApp small {
        color: #b8cce0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# 4. COMMON API AND IMAGE HELPERS
# ==========================================================

def api_get(url, timeout=10):
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except (requests.RequestException, ValueError):
        return None


def check_api():
    return api_get(HEALTH_URL, timeout=5)


def load_metrics(url):
    return api_get(url, timeout=15)


def encode_image(file_bytes):
    return base64.b64encode(file_bytes).decode("utf-8")


def make_prediction(url, file_bytes, source_format, timeout=180):
    payload = {
        "image_base64": encode_image(file_bytes),
        "source_format": source_format,
    }
    response = requests.post(url, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def preview_uploaded_file(file_bytes, extension):
    """Create a display preview. Original DICOM bytes are sent to the API."""
    if extension == ".dcm":
        ds = pydicom.dcmread(io.BytesIO(file_bytes))
        pixels = ds.pixel_array

        # Select the first frame for preview when multi-frame.
        if pixels.ndim == 3 and pixels.shape[-1] not in (3, 4):
            pixels = pixels[0]

        if pixels.ndim == 3:
            pixels = pixels.astype(np.float32)
            if pixels.shape[-1] == 4:
                pixels = pixels[:, :, :3]
            pixels = np.nan_to_num(pixels)
            low, high = np.percentile(pixels, [1, 99])
            pixels = np.clip(pixels, low, high)
            if high > low:
                pixels = (pixels - low) / (high - low) * 255
            else:
                pixels = np.zeros_like(pixels)
            preview = Image.fromarray(np.uint8(pixels)).convert("RGB")
        else:
            pixels = pixels.astype(np.float32)
            slope = float(getattr(ds, "RescaleSlope", 1))
            intercept = float(getattr(ds, "RescaleIntercept", 0))
            pixels = np.nan_to_num(pixels * slope + intercept)
            low, high = np.percentile(pixels, [1, 99])
            pixels = np.clip(pixels, low, high)
            if high > low:
                pixels = (pixels - low) / (high - low) * 255
            else:
                pixels = np.zeros_like(pixels)
            if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
                pixels = 255 - pixels
            preview = Image.fromarray(np.uint8(pixels)).convert("RGB")

        return preview

    image = Image.open(io.BytesIO(file_bytes))
    image.load()
    return image.convert("RGB")


def upload_details(uploaded_file):
    file_bytes = uploaded_file.getvalue()
    extension = Path(uploaded_file.name).suffix.lower()

    if len(file_bytes) > MAX_IMAGE_SIZE:
        raise ValueError("Maximum supported upload size is 10 MB.")
    if extension not in [f".{item}" for item in SUPPORTED_TYPES]:
        raise ValueError("Unsupported file format.")

    preview = preview_uploaded_file(file_bytes, extension)
    source_format = "DICOM" if extension == ".dcm" else "IMAGE"

    return file_bytes, preview, source_format, extension


def show_api_error(error):
    detail = None
    try:
        detail = error.response.json().get("detail")
    except Exception:
        pass
    st.error(detail or f"Prediction API request failed: {error}")


def safe_percent(value):
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return "N/A"


# ==========================================================
# 5. HEADER AND SIDEBAR
# ==========================================================

st.title("🧠 RadiaSense")
st.subheader("EXPLAINABLE DIAGNOSTIC IMAGING ASSISTANT")
st.write(
    "An experimental AI platform for brain MRI classification, "
    "chest X-ray classification, visual explanations, structured "
    "educational reporting and model monitoring."
)
st.warning(
    "EDUCATIONAL RESEARCH PROTOTYPE ONLY. This application is not "
    "approved for medical diagnosis. All results require review "
    "by a qualified radiologist."
)

health = check_api()

with st.sidebar:
    st.title("⚙️ System Dashboard")
    st.caption("RADIASENSE AI PLATFORM")

    if health:
        st.success("Prediction API: Connected")
        st.write(f"API status: {health.get('status', 'Unknown')}")
        st.write(f"Device: {health.get('device', 'Unknown')}")
        st.write(f"MRI model: {'Loaded' if health.get('mri_model_loaded') else 'Unavailable'}")
        st.write(f"X-ray model: {'Loaded' if health.get('xray_model_loaded') else 'Unavailable'}")
        st.write(f"ViT model: {'Loaded' if health.get('vit_model_loaded') else 'Unavailable'}")
    else:
        st.error("Prediction API: Disconnected")
        st.caption("Start FastAPI before analyzing images.")

    st.divider()
    st.markdown("**Model Architectures**")
    st.info("ResNet18 · Vision Transformer")
    st.markdown("**Supported Formats**")
    st.info("JPG · JPEG · PNG · DICOM")
    st.markdown("**Available Tasks**")
    st.write("• 4-class brain MRI classification")
    st.write("• Binary chest X-ray classification")
    st.write("• 14-label ChestMNIST classification")
    st.divider()
    if st.button("🔄 Refresh API Status", use_container_width=True):
        st.rerun()


# ==========================================================
# 6. MAIN WORKSPACE TABS
# ==========================================================

mri_tab, xray_tab, vit_tab, performance_tab, audit_tab = st.tabs(
    [
        "🧠 Brain MRI",
        "🩻 Chest X-ray",
        "🔬 14-label ViT",
        "📈 Model Performance",
        "📋 Audit History",
    ]
)


# ==========================================================
# 7. MRI ANALYSIS
# ==========================================================

with mri_tab:
    st.header("📁 Brain MRI Analysis")
    st.caption("Four-class MRI image classification with Grad-CAM explanation.")

    mri_upload = st.file_uploader(
        "Upload a brain MRI image",
        type=SUPPORTED_TYPES,
        key="mri_upload",
        help="Accepts JPG, JPEG, PNG and MR DICOM files.",
    )

    if mri_upload is not None:
        try:
            file_bytes, preview, source_format, extension = upload_details(mri_upload)
            st.session_state.mri_preview = preview

            col_a, col_b = st.columns(2)
            with col_a:
                st.subheader("Uploaded MRI")
                st.image(preview, use_container_width=True)
            with col_b:
                st.subheader("Image Information")
                st.write(f"**Filename:** {mri_upload.name}")
                st.write(f"**Dimensions:** {preview.width} × {preview.height}")
                st.write(f"**Format:** {extension.upper()}")
                st.write(f"**File size:** {len(file_bytes) / 1024:.2f} KB")
                st.write(f"**API source format:** {source_format}")

            if st.button("🔍 Analyze MRI Scan", type="primary", use_container_width=True, key="run_mri"):
                if not health:
                    st.error("FastAPI is unavailable. Start the API server first.")
                else:
                    with st.spinner("Running MRI classification and Grad-CAM..."):
                        try:
                            result = make_prediction(PREDICT_URL, file_bytes, source_format)
                            st.session_state.mri_result = result
                            st.session_state.mri_filename = mri_upload.name
                            st.success("MRI analysis completed.")
                        except requests.RequestException as error:
                            show_api_error(error)
                        except ValueError as error:
                            st.error(f"Invalid API response: {error}")
        except Exception as error:
            st.error(f"Unable to process the uploaded MRI: {error}")

    result = st.session_state.mri_result
    if result:
        st.divider()
        st.subheader("📊 MRI Classification Results")
        prediction = result.get("prediction", "Unavailable")
        confidence = result.get("confidence_percent")
        scores = result.get("class_scores") or {}

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Category", str(prediction).upper())
        c2.metric("Model Confidence", safe_percent(confidence))
        c3.metric("Number of Categories", len(scores))
        st.caption("Model confidence is not clinical certainty.")

        if scores:
            score_df = pd.DataFrame(
                {"MRI Category": list(scores.keys()), "Probability (%)": list(scores.values())}
            )
            st.subheader("Class Probability Distribution")
            st.bar_chart(score_df.set_index("MRI Category"))
            st.dataframe(score_df, use_container_width=True, hide_index=True)

        gradcam_data = result.get("gradcam_image_base64")
        if gradcam_data:
            st.divider()
            st.subheader("🔥 Grad-CAM Explainability")
            try:
                gradcam_bytes = base64.b64decode(gradcam_data, validate=True)
                gradcam_image = Image.open(io.BytesIO(gradcam_bytes))
                left, right = st.columns(2)
                with left:
                    st.write("**Original MRI preview**")
                    if st.session_state.mri_preview is not None:
                        st.image(st.session_state.mri_preview, use_container_width=True)
                with right:
                    st.write("**Grad-CAM visualization**")
                    st.image(gradcam_image, use_container_width=True)
                st.info(
                    "Grad-CAM highlights image regions that influenced the model prediction. "
                    "It is not a tumor segmentation mask."
                )
            except Exception as error:
                st.error(f"Unable to display Grad-CAM: {error}")

        report = result.get("report") or {}
        st.divider()
        st.subheader("📄 Structured MRI Analysis Report")
        st.write(f"**Report:** {report.get('report_title', 'RadiaSense Educational Report')}")
        st.write(f"**Modality:** {report.get('modality', 'MRI')}")
        st.write(f"**Model:** {report.get('model', 'ResNet18')}")
        st.write(f"**Predicted category:** {report.get('predicted_category', prediction)}")
        st.write(f"**Observation:** {report.get('model_observation', 'Not available')}")
        st.write(f"**Confidence interpretation:** {report.get('confidence_level', 'Not available')}")
        st.write(f"**Explainability:** {report.get('explainability', 'Not available')}")
        st.caption("This is a template-based educational model observation, not a radiologist-authored report.")

        score_lines = "\n".join(
            f"{name}: {value}%"
            for name, value in scores.items()
        )
        report_text = f"""RADIASENSE
EXPERIMENTAL MRI ANALYSIS REPORT
===========================================

Image filename: {st.session_state.mri_filename or 'MRI image'}
Analysis time: {datetime.now().isoformat(timespec='seconds')}

MODEL INFORMATION
-------------------------------------------
Architecture: ResNet18
Imaging modality: MRI
Task: Four-class image classification

CLASSIFICATION RESULT
-------------------------------------------
Predicted category: {prediction}
Model confidence: {confidence if confidence is not None else 'N/A'}%

CLASS PROBABILITIES
-------------------------------------------
{score_lines}

STRUCTURED MODEL OBSERVATION
-------------------------------------------
{report.get('model_observation', 'Not available')}

CONFIDENCE INTERPRETATION
-------------------------------------------
{report.get('confidence_level', 'Not available')}

EXPLAINABILITY
-------------------------------------------
{report.get('explainability', 'Not available')}

DISCLAIMER
-------------------------------------------
{report.get('disclaimer', 'Educational use only.')}
This is not a clinical diagnosis or a substitute for a qualified radiologist.
"""
        st.download_button(
            "⬇️ Download MRI Analysis Report",
            data=report_text,
            file_name="radiasense_mri_report.txt",
            mime="text/plain",
        )


# ==========================================================
# 8. BINARY CHEST X-RAY ANALYSIS
# ==========================================================

with xray_tab:
    st.header("🩻 Binary Chest X-ray Classification")
    st.caption("ResNet18 model trained for the Normal/Pneumonia classes in PneumoniaMNIST.")

    xray_upload = st.file_uploader(
        "Upload a chest X-ray image",
        type=SUPPORTED_TYPES,
        key="xray_upload",
        help="Accepts JPG, JPEG, PNG and supported chest X-ray DICOM files.",
    )

    if xray_upload is not None:
        try:
            file_bytes, preview, source_format, extension = upload_details(xray_upload)
            st.session_state.xray_preview = preview
            left, right = st.columns(2)
            with left:
                st.image(preview, caption="Uploaded chest X-ray", use_container_width=True)
            with right:
                st.write(f"**Filename:** {xray_upload.name}")
                st.write(f"**Dimensions:** {preview.width} × {preview.height}")
                st.write(f"**Format:** {extension.upper()}")
                st.write(f"**Size:** {len(file_bytes) / 1024:.2f} KB")

            if st.button("🔍 Analyze Chest X-ray", type="primary", use_container_width=True, key="run_xray"):
                if not health:
                    st.error("FastAPI is unavailable. Start the API server first.")
                else:
                    with st.spinner("Running binary chest X-ray classification..."):
                        try:
                            result = make_prediction(XRAY_PREDICT_URL, file_bytes, source_format)
                            st.session_state.xray_result = result
                            st.session_state.xray_filename = xray_upload.name
                            st.success("Chest X-ray analysis completed.")
                        except requests.RequestException as error:
                            show_api_error(error)
        except Exception as error:
            st.error(f"Unable to process the chest X-ray: {error}")

    result = st.session_state.xray_result
    if result:
        st.divider()
        st.subheader("📊 Binary Classification Result")
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Category", str(result.get("prediction", "N/A")).upper())
        c2.metric("Model Confidence", safe_percent(result.get("confidence_percent")))
        c3.metric("Model", result.get("model", "ResNet18"))
        scores = result.get("class_scores") or {}
        if scores:
            score_df = pd.DataFrame(
                {"Category": list(scores.keys()), "Probability (%)": list(scores.values())}
            )
            st.bar_chart(score_df.set_index("Category"))
            st.dataframe(score_df, use_container_width=True, hide_index=True)
        st.warning(
            result.get(
                "disclaimer",
                "Experimental PneumoniaMNIST classification only; not a clinical diagnosis.",
            )
        )


# ==========================================================
# 9. 14-LABEL CHESTMNIST VISION TRANSFORMER
# ==========================================================

with vit_tab:
    st.header("🔬 14-label Chest X-ray Classification")
    st.caption(
        "Vision Transformer with independent label scores. "
        "This is a multi-label task; several labels may be selected together."
    )

    vit_upload = st.file_uploader(
        "Upload a chest X-ray image for 14-label analysis",
        type=SUPPORTED_TYPES,
        key="vit_upload",
    )

    if vit_upload is not None:
        try:
            file_bytes, preview, source_format, extension = upload_details(vit_upload)
            st.session_state.multilabel_preview = preview
            left, right = st.columns(2)
            with left:
                st.image(preview, caption="Uploaded chest X-ray", use_container_width=True)
            with right:
                st.write(f"**Filename:** {vit_upload.name}")
                st.write(f"**Dimensions:** {preview.width} × {preview.height}")
                st.write(f"**Format:** {extension.upper()}")
                st.write(f"**Size:** {len(file_bytes) / 1024:.2f} KB")

            if st.button("🔍 Run 14-label ViT Analysis", type="primary", use_container_width=True, key="run_vit"):
                if not health:
                    st.error("FastAPI is unavailable. Start the API server first.")
                else:
                    with st.spinner("Running ChestMNIST Vision Transformer..."):
                        try:
                            result = make_prediction(MULTILABEL_PREDICT_URL, file_bytes, source_format)
                            st.session_state.multilabel_result = result
                            st.session_state.multilabel_filename = vit_upload.name
                            st.success("14-label analysis completed.")
                        except requests.RequestException as error:
                            show_api_error(error)
        except Exception as error:
            st.error(f"Unable to process the uploaded image: {error}")

    result = st.session_state.multilabel_result
    if result:
        st.divider()
        st.subheader("📊 Multi-label Classification Results")
        labels = result.get("predicted_labels") or []
        scores = result.get("class_scores") or {}
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted Labels", len(labels))
        c2.metric("Total Labels", len(scores) if scores else 14)
        c3.metric("Model", result.get("model", "ChestMNIST ViT"))

        if labels:
            st.write("**Labels selected by the model's validation-derived thresholds:**")
            st.write(", ".join(str(label) for label in labels))
        else:
            st.info("No labels crossed their configured thresholds for this image.")

        if scores:
            score_df = pd.DataFrame(
                {"Finding label": list(scores.keys()), "Model score (%)": list(scores.values())}
            )
            score_df["Model score (%)"] = pd.to_numeric(
                score_df["Model score (%)"], errors="coerce"
            )
            score_df = score_df.sort_values("Model score (%)", ascending=False)
            st.subheader("All 14 label scores")
            st.bar_chart(score_df.set_index("Finding label"))
            st.dataframe(score_df, use_container_width=True, hide_index=True)

        st.warning(
            result.get(
                "disclaimer",
                "Experimental ChestMNIST multi-label model output, not confirmed findings or a clinical diagnosis.",
            )
        )
        st.caption(
            "Scores are independent model outputs, not mutually exclusive probabilities. "
            "The ViT model's measured test performance is shown in the performance tab."
        )


# ==========================================================
# 10. MODEL PERFORMANCE DASHBOARDS
# ==========================================================

def display_metric_summary(metrics, title):
    st.subheader(title)
    if not isinstance(metrics, dict) or "message" in metrics:
        st.info((metrics or {}).get("message", "Metrics are unavailable."))
        return

    preferred = [
        ("Accuracy", ["accuracy", "test_accuracy"]),
        ("Macro precision", ["precision_macro", "macro_precision"]),
        ("Macro recall", ["recall_macro", "macro_recall"]),
        ("Macro F1", ["f1_macro", "macro_f1"]),
        ("Micro F1", ["f1_micro", "micro_f1"]),
        ("Weighted F1", ["f1_weighted", "weighted_f1"]),
        ("Average inference", ["average_inference_ms_per_image", "avg_inference_ms"]),
    ]

    shown = []
    for label, candidates in preferred:
        value = next((metrics[key] for key in candidates if key in metrics), None)
        if value is not None and isinstance(value, (int, float)):
            shown.append((label, value))

    if shown:
        cols = st.columns(min(4, len(shown)))
        for index, (label, value) in enumerate(shown):
            if "inference" in label.lower():
                display = f"{value:.2f} ms"
            elif abs(float(value)) <= 1.0:
                display = f"{float(value) * 100:.2f}%"
            else:
                display = f"{float(value):.2f}%"
            cols[index % len(cols)].metric(label, display)

    details = []
    for key, value in metrics.items():
        if isinstance(value, (str, int, float, bool)):
            details.append({"Metric": key.replace("_", " ").title(), "Value": value})
    if details:
        with st.expander("View available evaluation details"):
            st.dataframe(pd.DataFrame(details), use_container_width=True, hide_index=True)

    class_names = metrics.get("class_names") or metrics.get("labels")
    class_report = metrics.get("classification_report")
    if isinstance(class_report, dict):
        rows = []
        for class_name, values in class_report.items():
            if isinstance(values, dict) and any(
                key in values for key in ("precision", "recall", "f1-score", "f1")
            ):
                rows.append({
                    "Class": class_name,
                    "Precision": values.get("precision"),
                    "Recall": values.get("recall"),
                    "F1": values.get("f1-score", values.get("f1")),
                    "Support": values.get("support"),
                })
        if rows:
            st.write("**Class-wise evaluation**")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    confusion = metrics.get("confusion_matrix")
    if confusion is not None:
        try:
            cm = np.asarray(confusion)
            if cm.ndim == 2:
                labels = class_names if class_names and len(class_names) == cm.shape[0] else [
                    str(i) for i in range(cm.shape[0])
                ]
                fig, ax = plt.subplots(figsize=(7, 5))
                plot = ax.imshow(cm, interpolation="nearest", cmap="Blues")
                fig.colorbar(plot, ax=ax)
                ax.set(
                    xticks=np.arange(len(labels)),
                    yticks=np.arange(len(labels)),
                    xticklabels=labels,
                    yticklabels=labels,
                    xlabel="Predicted",
                    ylabel="Actual",
                    title=f"{title} confusion matrix",
                )
                plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
                threshold = cm.max() / 2 if cm.size else 0
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        ax.text(
                            j, i, str(cm[i, j]),
                            ha="center", va="center",
                            color="white" if cm[i, j] > threshold else "black",
                        )
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        except Exception:
            st.caption("Confusion matrix could not be displayed from the supplied metrics.")

    if isinstance(metrics.get("per_label_metrics"), dict):
        per_label = metrics["per_label_metrics"]
        rows = []
        for label, values in per_label.items():
            if isinstance(values, dict):
                rows.append({"Label": label, **values})
        if rows:
            st.write("**Per-label evaluation**")
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


with performance_tab:
    st.header("📈 Model Performance & Evaluation Dashboard")
    st.caption("Evaluation values are read from the API's saved test metrics.")

    mri_metrics = load_metrics(METRICS_URL)
    xray_metrics = load_metrics(XRAY_METRICS_URL)
    vit_metrics = load_metrics(MULTILABEL_METRICS_URL)

    with st.expander("Brain MRI — ResNet18", expanded=True):
        display_metric_summary(mri_metrics, "Brain MRI ResNet18")

    with st.expander("Binary chest X-ray — ResNet18", expanded=True):
        display_metric_summary(xray_metrics, "Binary chest X-ray ResNet18")

    with st.expander("14-label ChestMNIST — Vision Transformer", expanded=True):
        display_metric_summary(vit_metrics, "ChestMNIST Vision Transformer")

    st.info(
        "The binary X-ray model and 14-label ViT are separate models with different tasks. "
        "Their metrics should not be compared as if they solve the same classification problem."
    )
    st.warning(
        "The ViT is an experimental ChestMNIST model. Its measured evaluation performance "
        "is limited; its outputs must not be interpreted as confirmed clinical findings."
    )


# ==========================================================
# 11. CENTRALIZED PREDICTION AUDIT HISTORY
# ==========================================================

with audit_tab:
    st.header("📋 Prediction Audit History")
    st.caption(
        "Records are retrieved from the FastAPI centralized audit endpoint. "
        "This interface does not write to the legacy local prediction_audit.csv."
    )

    if st.button("🔄 Refresh Audit History", key="refresh_audit"):
        st.rerun()

    audit_data = api_get(f"{AUDIT_URL}?limit=1000", timeout=15)

    if audit_data is None:
        st.error("Unable to retrieve audit history. Check the API connection.")
    else:
        records = audit_data.get("records", [])
        st.write(f"**Records returned:** {audit_data.get('count', len(records))}")

        if records:
            audit_df = pd.DataFrame(records)

            # Display only the privacy-conscious fields emitted by the API.
            preferred_columns = [
                "timestamp_utc",
                "request_id",
                "modality",
                "source_format",
                "model_name",
                "prediction",
                "confidence_percent",
                "status",
                "processing_time_ms",
                "error_type",
            ]
            visible_columns = [column for column in preferred_columns if column in audit_df.columns]
            if visible_columns:
                audit_df = audit_df[visible_columns]

            st.dataframe(audit_df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download Retrieved Audit Records",
                data=audit_df.to_csv(index=False),
                file_name="radiasense_central_audit_log.csv",
                mime="text/csv",
            )
        else:
            st.info("No prediction audit records are available yet.")


# ==========================================================
# 12. FOOTER
# ==========================================================

st.divider()
st.caption(
    "RadiaSense | ResNet18 | Vision Transformer | DICOM | "
    "Grad-CAM | FastAPI | Centralized Audit"
)
st.caption(
    "Experimental research prototype. Not intended for clinical diagnosis "
    "or treatment decisions."
)
