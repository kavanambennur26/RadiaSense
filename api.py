
import base64
import csv
import gc
import io
import json
import threading
import time
from functools import wraps
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from PIL import Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from torchvision import transforms

from radiasense_core import (
    AUDIT_FILE,
    CHESTMNIST_LABELS,
    ChestMNISTViT,
    append_audit_event,
    generate_request_id,
    predict_chestmnist,
    read_dicom_image,
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

MRI_MODEL_PATH = BASE_DIR / "models" / "radiasense_resnet18.pth"
MRI_METRICS_PATH = OUTPUT_DIR / "metrics.json"

XRAY_MODEL_PATH = BASE_DIR / "models" / "radiasense_xray_resnet18.pth"
XRAY_METRICS_PATH = OUTPUT_DIR / "xray_metrics.json"

VIT_MODEL_PATH = BASE_DIR / "models" / "radiasense_chestmnist_vit.pth"
VIT_METRICS_PATH = OUTPUT_DIR / "chestmnist_metrics.json"

DEVICE = torch.device("cpu")
IMAGE_SIZE = 160
MAX_IMAGE_SIZE = 10 * 1024 * 1024

XRAY_DICOM_MODALITIES = {"CR", "DX", "DR"}

app = FastAPI(
    title="RadiaSense - Explainable Diagnostic Imaging Assistant",
    description=(
        "Experimental Brain MRI and Chest X-ray platform "
        "with DICOM processing, ResNet18, Vision Transformer, "
        "Grad-CAM and privacy-conscious audit logging."
    ),
    version="3.0.0"
)


# =====================================================
# 2-4. LAZY MODEL LOADING
# =====================================================

# Only one model is resident at a time. Requests are serialized to
# prevent one request from unloading a model another request is using.
mri_model = None
xray_model = None
vit_model = None

MRI_CLASS_NAMES = None
XRAY_CLASS_NAMES = ["Normal", "Pneumonia"]
VIT_THRESHOLDS = None

MODEL_LOCK = threading.RLock()


def release_loaded_models():
    """Release model references after each prediction request."""
    global mri_model, xray_model, vit_model

    mri_model = None
    xray_model = None
    vit_model = None

    gc.collect()


def load_mri_model():
    """Load the MRI ResNet18 only when an MRI request arrives."""
    global mri_model, MRI_CLASS_NAMES

    if mri_model is not None:
        return mri_model

    if not MRI_MODEL_PATH.exists():
        raise FileNotFoundError("MRI model checkpoint not found.")

    checkpoint = torch.load(
        MRI_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    MRI_CLASS_NAMES = list(checkpoint["class_names"])

    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(
        model.fc.in_features,
        len(MRI_CLASS_NAMES)
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    del checkpoint
    mri_model = model
    return mri_model


def load_xray_model():
    """Load the binary chest X-ray ResNet18 only when requested."""
    global xray_model

    if xray_model is not None:
        return xray_model

    if not XRAY_MODEL_PATH.exists():
        raise FileNotFoundError("Chest X-ray model checkpoint not found.")

    model = torchvision.models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    checkpoint = torch.load(
        XRAY_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
    model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    del checkpoint
    xray_model = model
    return xray_model


def load_vit_model():
    """Load the ChestMNIST Vision Transformer only when requested."""
    global vit_model, VIT_THRESHOLDS

    if vit_model is not None:
        return vit_model

    if not VIT_MODEL_PATH.exists():
        raise FileNotFoundError("ChestMNIST ViT checkpoint not found.")

    checkpoint = torch.load(
        VIT_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if checkpoint.get("labels") != CHESTMNIST_LABELS:
        raise ValueError(
            "ViT checkpoint label order does not match the core module."
        )

    model = ChestMNISTViT(
        image_size=checkpoint["image_size"],
        patch_size=checkpoint["patch_size"],
        embed_dim=checkpoint["embed_dim"],
        num_heads=checkpoint["heads"],
        depth=checkpoint["depth"],
        num_classes=len(CHESTMNIST_LABELS)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    thresholds = [float(value) for value in checkpoint["thresholds"]]
    if len(thresholds) != 14:
        raise ValueError("ViT checkpoint must contain 14 thresholds.")

    VIT_THRESHOLDS = thresholds
    del checkpoint

    vit_model = model
    return vit_model


def serialized_model_request(function):
    """Serialize inference and release model memory after each request."""
    @wraps(function)
    def wrapper(*args, **kwargs):
        with MODEL_LOCK:
            try:
                return function(*args, **kwargs)
            finally:
                release_loaded_models()
    return wrapper


# =====================================================
# 5. IMAGE PREPROCESSING
# =====================================================

mri_preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def preprocess_xray(image):

    image = image.convert("L")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(array).unsqueeze(0)
    tensor = tensor.repeat(3, 1, 1)

    return tensor.unsqueeze(0).to(DEVICE)


# =====================================================
# 6. REQUEST VALIDATION
# =====================================================

class ImageRequest(BaseModel):

    image_base64: str = Field(
        min_length=1,
        description="Base64-encoded image or DICOM file"
    )

    source_format: str = Field(
        default="IMAGE",
        description="IMAGE or DICOM"
    )

    frame_index: int = Field(
        default=0,
        ge=0,
        description="DICOM frame index"
    )


# =====================================================
# 7. COMMON IMAGE DECODING AND DICOM VALIDATION
# =====================================================

def decode_request_image(request):

    source_format = request.source_format.strip().upper()

    if source_format not in {"IMAGE", "DICOM"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported source format."
        )

    encoded = request.image_base64

    if encoded.startswith("data:"):
        encoded = encoded.split(",", 1)[1]

    if len(encoded) > ((MAX_IMAGE_SIZE + 2) // 3) * 4 + 8:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 10 MB."
        )

    try:
        file_bytes = base64.b64decode(
            encoded,
            validate=True
        )
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid base64 image data."
        )

    if not file_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(file_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum upload size is 10 MB."
        )

    metadata = {
        "source_format": source_format,
        "modality": "IMAGE"
    }

    if source_format == "DICOM":

        try:
            image, metadata = read_dicom_image(
                file_bytes,
                frame_index=request.frame_index
            )
        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Unable to process the supplied DICOM file."
            )

    else:

        try:
            image = Image.open(
                io.BytesIO(file_bytes)
            )

            image.load()
            image = image.convert("RGB")

        except Exception:
            raise HTTPException(
                status_code=400,
                detail="Invalid or unsupported image."
            )

    return image, metadata


def validate_modality(metadata, allowed_modalities, expected_name):

    if metadata["source_format"] != "DICOM":
        return

    actual_modality = metadata.get(
        "modality",
        "UNKNOWN"
    ).strip().upper()

    if actual_modality not in allowed_modalities:
        raise HTTPException(
            status_code=400,
            detail=(
                f"This endpoint requires {expected_name} DICOM data. "
                "The supplied DICOM modality is not supported."
            )
        )


# =====================================================
# 8. METRICS
# =====================================================

def load_metrics(path):

    if not path.exists():
        return {
            "message": "Model metrics are unavailable."
        }

    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)

    except Exception:
        return {
            "message": "Unable to read model metrics."
        }


# =====================================================
# 9. MRI GRAD-CAM
# =====================================================

def generate_gradcam(model, image_tensor, predicted_index):

    activations = []
    gradients = []

    target_layer = model.layer4[-1].conv2

    def forward_hook(module, inputs, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    forward_handle = target_layer.register_forward_hook(
        forward_hook
    )

    backward_handle = target_layer.register_full_backward_hook(
        backward_hook
    )

    try:

        model.zero_grad()

        output = model(image_tensor)

        output[0, predicted_index].backward()

        feature_maps = activations[0]
        grads = gradients[0]

        weights = grads.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * feature_maps).sum(
            dim=1,
            keepdim=True
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        return cam

    finally:
        forward_handle.remove()
        backward_handle.remove()


def create_heatmap_image(original_image, heatmap):

    original = original_image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    original_array = (
        np.asarray(original).astype(np.float32) / 255.0
    )

    red = heatmap
    green = np.clip(
        1.5 - np.abs(4 * heatmap - 2), 0, 1
    )
    blue = 1 - heatmap

    colored_map = np.stack(
        [red, green, blue],
        axis=-1
    )

    overlay = (
        0.55 * original_array +
        0.45 * colored_map
    )

    overlay = np.clip(overlay, 0, 1)

    result = Image.fromarray(
        np.uint8(overlay * 255)
    )

    buffer = io.BytesIO()
    result.save(buffer, format="PNG")

    return base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")


# =====================================================
# 10. STRUCTURED MRI REPORT
# =====================================================

def generate_mri_report(predicted_class, confidence, scores):

    descriptions = {
        "glioma": "Glioma category received the highest model score.",
        "meningioma": "Meningioma category received the highest model score.",
        "notumor": "No-tumor category received the highest model score.",
        "pituitary": "Pituitary category received the highest model score."
    }

    if confidence >= 0.90:
        confidence_level = "High model confidence"
    elif confidence >= 0.70:
        confidence_level = "Moderate model confidence"
    else:
        confidence_level = "Low model confidence"

    return {
        "report_title": "RadiaSense Experimental MRI Report",
        "modality": "MRI",
        "model": "ImageNet-pretrained ResNet18",
        "predicted_category": predicted_class,
        "model_confidence": round(confidence * 100, 2),
        "confidence_level": confidence_level,
        "model_observation": descriptions.get(
            predicted_class,
            "Model classification generated."
        ),
        "class_probability_scores": {
            name: round(score * 100, 2)
            for name, score in scores.items()
        },
        "explainability": "Grad-CAM activation heatmap generated.",
        "disclaimer": (
            "Educational model output, not a radiologist's report "
            "or a medical diagnosis. Model confidence is not "
            "clinical certainty. A qualified radiologist must "
            "review the scan."
        )
    }


# =====================================================
# 11. CENTRAL AUDIT HELPER
# =====================================================

def record_audit(
    request_id,
    modality,
    source_format,
    model_name,
    started,
    status,
    prediction=None,
    confidence=None,
    scores=None,
    error_type=None
):

    processing_time = (
        time.perf_counter() - started
    ) * 1000

    try:
        append_audit_event(
            request_id=request_id,
            modality=modality,
            source_format=source_format,
            model_name=model_name,
            prediction=prediction,
            confidence_percent=confidence,
            label_scores=scores or {},
            status=status,
            processing_time_ms=processing_time,
            error_type=error_type
        )
    except Exception:
        # Do not expose audit implementation details to API users.
        pass


# =====================================================
# 12. HOME, HEALTH AND MONITORING
# =====================================================

@app.get("/")
def home():

    return {
        "application": "RadiaSense",
        "status": "running",
        "architecture": [
            "ResNet18",
            "Vision Transformer"
        ],
        "modalities": [
            "Brain MRI",
            "Chest X-ray"
        ],
        "mri_classes": MRI_CLASS_NAMES or [],
        "xray_classes": XRAY_CLASS_NAMES,
        "multilabel_classes": CHESTMNIST_LABELS,
        "features": [
            "DICOM image processing",
            "Four-class brain MRI classification",
            "Binary chest X-ray classification",
            "14-label ChestMNIST ViT classification",
            "MRI Grad-CAM explainability",
            "Structured educational MRI reports",
            "Centralized privacy-conscious audit logging",
            "Model performance monitoring"
        ]
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "mri_model_loaded": mri_model is not None,
        "xray_model_loaded": xray_model is not None,
        "vit_model_loaded": vit_model is not None,
        "device": str(DEVICE)
    }


@app.get("/metrics")
def metrics():
    return load_metrics(MRI_METRICS_PATH)


@app.get("/xray-metrics")
def xray_metrics():
    return load_metrics(XRAY_METRICS_PATH)


@app.get("/chestmnist-metrics")
def chestmnist_metrics():
    return load_metrics(VIT_METRICS_PATH)


@app.get("/audit")
def audit_history(limit: int = 200):

    limit = max(1, min(limit, 1000))

    if not AUDIT_FILE.exists():
        return {"records": [], "count": 0}

    try:
        with open(
            AUDIT_FILE,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            records = list(csv.DictReader(file))

        records = records[-limit:]
        records.reverse()

        return {
            "records": records,
            "count": len(records)
        }

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to retrieve audit history."
        )


# =====================================================
# 13. BRAIN MRI PREDICTION
# =====================================================

@app.post("/predict")
@serialized_model_request
def predict_mri(request: ImageRequest):

    request_id = generate_request_id()
    started = time.perf_counter()

    source_format = request.source_format.strip().upper()
    prediction = None
    confidence = None
    scores = {}

    try:

        original_image, metadata = decode_request_image(request)

        source_format = metadata["source_format"]

        validate_modality(
            metadata,
            {"MR"},
            "brain MRI"
        )

        original_image = original_image.convert("RGB")

        model = load_mri_model()

        image_tensor = mri_preprocess(
            original_image
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            outputs = model(image_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0].cpu().numpy()

        predicted_index = int(np.argmax(probabilities))
        prediction = MRI_CLASS_NAMES[predicted_index]
        confidence = float(probabilities[predicted_index])

        scores = {
            name: round(float(probabilities[index]) * 100, 2)
            for index, name in enumerate(MRI_CLASS_NAMES)
        }

        heatmap = generate_gradcam(
            model,
            image_tensor,
            predicted_index
        )

        heatmap_base64 = create_heatmap_image(
            original_image,
            heatmap
        )

        report = generate_mri_report(
            prediction,
            confidence,
            {
                name: float(probabilities[index])
                for index, name in enumerate(MRI_CLASS_NAMES)
            }
        )

        record_audit(
            request_id,
            "MRI",
            source_format,
            "ResNet18 MRI",
            started,
            "SUCCESS",
            prediction,
            confidence * 100,
            scores
        )

        return {
            "application": "RadiaSense",
            "request_id": request_id,
            "modality": "MRI",
            "source_format": source_format,
            "prediction": prediction,
            "confidence_percent": round(confidence * 100, 2),
            "class_scores": scores,
            "gradcam_image_base64": heatmap_base64,
            "report": report
        }

    except HTTPException as error:

        record_audit(
            request_id,
            "MRI",
            source_format,
            "ResNet18 MRI",
            started,
            "FAILED",
            error_type=f"HTTPException_{error.status_code}"
        )
        raise

    except Exception as error:

        record_audit(
            request_id,
            "MRI",
            source_format,
            "ResNet18 MRI",
            started,
            "FAILED",
            error_type=type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="MRI prediction could not be completed."
        )


# =====================================================
# 14. BINARY CHEST X-RAY PREDICTION
# =====================================================

@app.post("/predict-xray")
@serialized_model_request
def predict_xray(request: ImageRequest):

    request_id = generate_request_id()
    started = time.perf_counter()

    source_format = request.source_format.strip().upper()
    prediction = None
    confidence = None
    scores = {}

    try:

        image, metadata = decode_request_image(request)
        source_format = metadata["source_format"]

        validate_modality(
            metadata,
            XRAY_DICOM_MODALITIES,
            "chest X-ray"
        )

        model = load_xray_model()
        image_tensor = preprocess_xray(image)

        with torch.no_grad():

            outputs = model(image_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0].cpu().numpy()

        predicted_index = int(np.argmax(probabilities))
        prediction = XRAY_CLASS_NAMES[predicted_index]
        confidence = float(probabilities[predicted_index])

        scores = {
            name: round(float(probabilities[index]) * 100, 2)
            for index, name in enumerate(XRAY_CLASS_NAMES)
        }

        record_audit(
            request_id,
            "Chest X-ray",
            source_format,
            "ResNet18 PneumoniaMNIST",
            started,
            "SUCCESS",
            prediction,
            confidence * 100,
            scores
        )

        return {
            "application": "RadiaSense",
            "request_id": request_id,
            "modality": "Chest X-ray",
            "source_format": source_format,
            "model": "ResNet18 PneumoniaMNIST",
            "prediction": prediction,
            "confidence_percent": round(confidence * 100, 2),
            "class_scores": scores,
            "disclaimer": (
                "Experimental binary classification using "
                "PneumoniaMNIST. Not a clinical diagnosis."
            )
        }

    except HTTPException as error:

        record_audit(
            request_id,
            "Chest X-ray",
            source_format,
            "ResNet18 PneumoniaMNIST",
            started,
            "FAILED",
            error_type=f"HTTPException_{error.status_code}"
        )
        raise

    except Exception as error:

        record_audit(
            request_id,
            "Chest X-ray",
            source_format,
            "ResNet18 PneumoniaMNIST",
            started,
            "FAILED",
            error_type=type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Chest X-ray prediction could not be completed."
        )


# =====================================================
# 15. 14-LABEL CHEST X-RAY VIT PREDICTION
# =====================================================

@app.post("/predict-multilabel")
@serialized_model_request
def predict_multilabel(request: ImageRequest):

    request_id = generate_request_id()
    started = time.perf_counter()

    source_format = request.source_format.strip().upper()

    try:

        image, metadata = decode_request_image(request)
        source_format = metadata["source_format"]

        validate_modality(
            metadata,
            XRAY_DICOM_MODALITIES,
            "chest X-ray"
        )

        model = load_vit_model()

        result = predict_chestmnist(
            model,
            image,
            VIT_THRESHOLDS,
            DEVICE
        )

        scores = result["class_scores"]
        predictions = result["predicted_labels"]

        record_audit(
            request_id,
            "Chest X-ray",
            source_format,
            "ChestMNIST ViT",
            started,
            "SUCCESS",
            prediction=json.dumps(predictions),
            confidence=None,
            scores=scores
        )

        return {
            "application": "RadiaSense",
            "request_id": request_id,
            "modality": "Chest X-ray",
            "source_format": source_format,
            "model": result["model"],
            "task": result["task"],
            "predicted_labels": predictions,
            "class_scores": scores,
            "positive_label_count": result["positive_label_count"],
            "disclaimer": (
                "Experimental 14-label classification using "
                "ChestMNIST. The scores are model outputs, "
                "not confirmed findings or clinical diagnoses."
            )
        }

    except HTTPException as error:

        record_audit(
            request_id,
            "Chest X-ray",
            source_format,
            "ChestMNIST ViT",
            started,
            "FAILED",
            error_type=f"HTTPException_{error.status_code}"
        )
        raise

    except Exception as error:

        record_audit(
            request_id,
            "Chest X-ray",
            source_format,
            "ChestMNIST ViT",
            started,
            "FAILED",
            error_type=type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail="Multi-label prediction could not be completed."
        )
