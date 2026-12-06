
import gradio as gr
import requests
import base64
import csv
import io
import uuid
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from PIL import Image


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

AUDIT_FILE = OUTPUT_DIR / "gradio_audit.csv"

API_BASE = "http://127.0.0.1:8000"

HEALTH_URL = f"{API_BASE}/health"
METRICS_URL = f"{API_BASE}/metrics"
PREDICT_URL = f"{API_BASE}/predict"

MAX_IMAGE_SIZE = 10 * 1024 * 1024


# ==========================================================
# 2. API HEALTH AND METRICS MONITORING
# ==========================================================

def check_system():

    try:
        health_response = requests.get(
            HEALTH_URL,
            timeout=10
        )

        health_response.raise_for_status()
        health = health_response.json()

        metrics_response = requests.get(
            METRICS_URL,
            timeout=10
        )

        metrics_response.raise_for_status()
        metrics = metrics_response.json()

        if health.get("model_loaded"):

            status = (
                "CONNECTED | ResNet18 model loaded | "
                f"Device: {health.get('device', 'Unknown')}"
            )

        else:
            status = (
                "API connected, but model is not loaded."
            )

        return status, metrics

    except requests.RequestException as error:

        return (
            f"API DISCONNECTED: {error}",
            {"status": "Metrics unavailable"}
        )

    except (ValueError, TypeError) as error:

        return (
            f"Invalid API response: {error}",
            {"status": "Metrics unavailable"}
        )


# ==========================================================
# 3. PRIVACY-AWARE AUDIT LOGGING
# ==========================================================

def save_audit_record(
    prediction,
    confidence,
    request_id,
    status="SUCCESS"
):

    record = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds"),

        "request_id": request_id,

        "predicted_category": prediction,

        "confidence_percent": round(
            float(confidence),
            2
        ),

        "status": status
    }

    file_exists = AUDIT_FILE.exists()

    with open(
        AUDIT_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(record.keys())
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(record)


# ==========================================================
# 4. STRUCTURED REPORT GENERATION
# ==========================================================

def create_report(result, request_id):

    report = result.get("report", {})

    scores = result.get("class_scores", {})

    score_text = "\n".join(
        f"{name}: {value:.2f}%"
        for name, value in scores.items()
    )

    prediction = result.get(
        "prediction",
        "Unavailable"
    )

    confidence = float(
        result.get("confidence_percent", 0)
    )

    timestamp = datetime.now(
        timezone.utc
    ).isoformat(timespec="seconds")

    report_text = f"""
RADIASENSE
EXPERIMENTAL MRI ANALYSIS REPORT
================================================

Request ID: {request_id}
Analysis Time (UTC): {timestamp}

MODEL INFORMATION
------------------------------------------------
Architecture: ImageNet-pretrained ResNet18
Modality: Brain MRI
Task: Four-class image classification

CLASSIFICATION RESULT
------------------------------------------------
Predicted Category: {prediction}
Model Confidence: {confidence:.2f}%

CLASS PROBABILITY DISTRIBUTION
------------------------------------------------
{score_text}

STRUCTURED MODEL OBSERVATION
------------------------------------------------
{report.get("model_observation", "Not available")}

CONFIDENCE INTERPRETATION
------------------------------------------------
{report.get("confidence_level", "Not available")}

EXPLAINABILITY
------------------------------------------------
{report.get("explainability", "Not available")}

DISCLAIMER
------------------------------------------------
{report.get("disclaimer", "Educational use only.")}

This is an experimental AI research prototype.
It is not a clinical diagnosis or a substitute
for assessment by a qualified radiologist.
"""

    report_path = OUTPUT_DIR / (
        f"radiasense_report_{request_id}.txt"
    )

    report_path.write_text(
        report_text,
        encoding="utf-8"
    )

    return report_text, str(report_path)


# ==========================================================
# 5. MRI IMAGE ANALYSIS
# ==========================================================

def analyze_mri(image):

    if image is None:

        return (
            "No image uploaded",
            "N/A",
            {},
            None,
            "Please upload a brain MRI image.",
            None
        )

    request_id = uuid.uuid4().hex[:12]

    try:

        # Convert image into RGB PNG.
        image_buffer = io.BytesIO()

        image.convert("RGB").save(
            image_buffer,
            format="PNG"
        )

        image_bytes = image_buffer.getvalue()

        if len(image_bytes) > MAX_IMAGE_SIZE:

            return (
                "Image too large",
                "N/A",
                {},
                None,
                "Maximum supported image size is 10 MB.",
                None
            )

        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        payload = {
            "image_base64": encoded_image
        }

        # Call existing FastAPI prediction endpoint.
        response = requests.post(
            PREDICT_URL,
            json=payload,
            timeout=180
        )

        response.raise_for_status()

        result = response.json()

        prediction = result["prediction"]

        confidence = float(
            result["confidence_percent"]
        )

        scores = result.get(
            "class_scores",
            {}
        )

        # Decode Grad-CAM visualization.
        gradcam_image = None

        gradcam_data = result.get(
            "gradcam_image_base64"
        )

        if gradcam_data:

            gradcam_bytes = base64.b64decode(
                gradcam_data,
                validate=True
            )

            gradcam_image = Image.open(
                io.BytesIO(gradcam_bytes)
            ).convert("RGB")

        # Generate downloadable report.
        report_text, report_path = create_report(
            result,
            request_id
        )

        # Save privacy-aware audit record.
        save_audit_record(
            prediction,
            confidence,
            request_id
        )

        return (
            prediction.upper(),
            f"{confidence:.2f}%",
            scores,
            gradcam_image,
            report_text,
            report_path
        )

    except requests.RequestException as error:

        return (
            "API ERROR",
            "N/A",
            {},
            None,
            f"Prediction API error: {error}",
            None
        )

    except Exception as error:

        return (
            "PROCESSING ERROR",
            "N/A",
            {},
            None,
            f"Unable to process MRI image: {error}",
            None
        )


# ==========================================================
# 6. AUDIT HISTORY
# ==========================================================

def load_audit_history():

    columns = [
        "timestamp_utc",
        "request_id",
        "predicted_category",
        "confidence_percent",
        "status"
    ]

    if not AUDIT_FILE.exists():

        return pd.DataFrame(columns=columns)

    try:

        return pd.read_csv(AUDIT_FILE)

    except Exception as error:

        return pd.DataFrame({
            "Error": [str(error)]
        })


# ==========================================================
# 7. INITIAL SYSTEM STATUS
# ==========================================================

initial_status, initial_metrics = check_system()


# ==========================================================
# 8. COMPLETE GRADIO INTERFACE
# ==========================================================

with gr.Blocks(
    title="RadiaSense | Imaging Intelligence"
) as demo:

    # ------------------------------------------------------
    # HEADER
    # ------------------------------------------------------

    gr.Markdown("""
    # 🧠 RadiaSense

    ## EXPLAINABLE DIAGNOSTIC IMAGING ASSISTANT

    Experimental brain MRI classification using
    ImageNet-pretrained ResNet18, Grad-CAM and FastAPI.

    **Educational research prototype only.
    Not intended for medical diagnosis.**
    """)

    # ------------------------------------------------------
    # SYSTEM MONITORING
    # ------------------------------------------------------

    gr.Markdown("---")
    gr.Markdown("## ⚙️ System Dashboard")

    with gr.Row():

        api_status = gr.Textbox(
            label="Prediction API Status",
            value=initial_status,
            interactive=False
        )

        refresh_button = gr.Button(
            "🔄 Refresh System Status"
        )

    metrics_output = gr.JSON(
        label="Model Evaluation Metrics",
        value=initial_metrics
    )

    refresh_button.click(
        fn=check_system,
        outputs=[
            api_status,
            metrics_output
        ]
    )

    # ------------------------------------------------------
    # IMAGE UPLOAD AND PREDICTION
    # ------------------------------------------------------

    gr.Markdown("---")
    gr.Markdown("## 📁 MRI Image Analysis")

    with gr.Row():

        with gr.Column():

            input_image = gr.Image(
                label="Upload Brain MRI",
                type="pil"
            )

            analyze_button = gr.Button(
                "🔍 Analyze MRI",
                variant="primary"
            )

        with gr.Column():

            prediction_output = gr.Textbox(
                label="Predicted Category",
                interactive=False
            )

            confidence_output = gr.Textbox(
                label="Model Confidence",
                interactive=False
            )

            scores_output = gr.JSON(
                label="Class Probability Distribution"
            )

    # ------------------------------------------------------
    # GRAD-CAM EXPLAINABILITY
    # ------------------------------------------------------

    gr.Markdown("---")
    gr.Markdown("## 🔥 Explainable AI - Grad-CAM")

    gradcam_output = gr.Image(
        label="Grad-CAM Visualization",
        type="pil"
    )

    gr.Markdown(
        "Grad-CAM highlights image regions that influenced "
        "the model prediction. It is not a segmentation mask."
    )

    # ------------------------------------------------------
    # STRUCTURED REPORT
    # ------------------------------------------------------

    gr.Markdown("---")
    gr.Markdown("## 📄 Structured MRI Analysis Report")

    report_output = gr.Textbox(
        label="Experimental Analysis Report",
        lines=16,
        interactive=False
    )

    download_output = gr.File(
        label="Download MRI Analysis Report"
    )

    analyze_button.click(
        fn=analyze_mri,
        inputs=input_image,
        outputs=[
            prediction_output,
            confidence_output,
            scores_output,
            gradcam_output,
            report_output,
            download_output
        ]
    )

    # ------------------------------------------------------
    # AUDIT HISTORY
    # ------------------------------------------------------

    gr.Markdown("---")
    gr.Markdown("## 📋 Prediction Audit History")

    audit_output = gr.Dataframe(
        label="Privacy-aware Prediction Records",
        interactive=False
    )

    audit_button = gr.Button(
        "View Audit History"
    )

    audit_button.click(
        fn=load_audit_history,
        outputs=audit_output
    )

    # ------------------------------------------------------
    # PRIVACY AND SAFETY
    # ------------------------------------------------------

    gr.Markdown("""
    ---

    ### Privacy and Safety

    - The Gradio audit log does not store uploaded image bytes.
    - Patient names and identifiers are not included in the
      audit records generated by this interface.
    - Audit records contain timestamps, request IDs,
      predicted categories and confidence values.
    - This implementation does not establish HIPAA compliance.
    - Model predictions are experimental and require
      qualified radiologist review.

    **RadiaSense | ResNet18 | Grad-CAM | FastAPI | Gradio**
    """)


# ==========================================================
# 9. LAUNCH APPLICATION
# ==========================================================

if __name__ == "__main__":

    demo.launch(
        theme=gr.themes.Soft(
            primary_hue="cyan",
            secondary_hue="blue",
            neutral_hue="slate"
        ),
        server_name="127.0.0.1",
        server_port=7862
    )
