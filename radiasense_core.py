
import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

import pydicom
from pydicom.pixel_data_handlers.util import (
    apply_modality_lut,
    apply_voi_lut
)


# ==========================================================
# 1. SHARED PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_FILE = OUTPUT_DIR / "audit_log.csv"


# ==========================================================
# 2. CHESTMNIST LABEL DEFINITIONS
# ==========================================================

CHESTMNIST_LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia"
]


# ==========================================================
# 3. REQUEST ID GENERATION
# ==========================================================

def generate_request_id():
    """Generate a unique identifier for an analysis request."""

    return uuid.uuid4().hex


# ==========================================================
# 4. DICOM IMAGE PROCESSING
# ==========================================================

def _normalize_grayscale(array, invert=False):
    """
    Convert a grayscale medical image into an 8-bit image.

    Uses percentile scaling to reduce the effect of extreme
    pixel values.
    """

    array = np.asarray(array, dtype=np.float32)

    array = np.nan_to_num(
        array,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    low = float(np.percentile(array, 1))
    high = float(np.percentile(array, 99))

    if high <= low:
        normalized = np.zeros(
            array.shape,
            dtype=np.uint8
        )
    else:
        clipped = np.clip(array, low, high)

        normalized = (
            (clipped - low) /
            (high - low) * 255.0
        ).astype(np.uint8)

    if invert:
        normalized = 255 - normalized

    return normalized


def read_dicom_image(
    file_bytes,
    frame_index=0
):
    """
    Read a DICOM file and return:

        PIL RGB image
        Privacy-safe image information

    Patient names, patient IDs, birth dates, accession
    numbers and other identifying metadata are never
    returned or written to the audit log.

    Supports grayscale and RGB images.
    For multi-frame files, the requested frame is selected.
    """

    if not isinstance(file_bytes, bytes):
        raise TypeError("DICOM input must be bytes.")

    if not file_bytes:
        raise ValueError("The DICOM file is empty.")

    try:
        dicom = pydicom.dcmread(
            io.BytesIO(file_bytes)
        )

        pixel_array = dicom.pixel_array

    except Exception as error:
        raise ValueError(
            "Unable to read DICOM pixel data. "
            "The file may be invalid or require an unavailable codec."
        ) from error

    if pixel_array.size == 0:
        raise ValueError("DICOM contains no image pixels.")

    number_of_frames = int(
        getattr(dicom, "NumberOfFrames", 1)
    )

    if number_of_frames > 1:

        if not 0 <= frame_index < number_of_frames:
            raise ValueError(
                f"Invalid frame index. "
                f"This file contains {number_of_frames} frames."
            )

        pixel_array = pixel_array[frame_index]

    elif frame_index != 0:
        raise ValueError(
            "Frame index must be zero for a single-frame DICOM."
        )

    photometric = str(
        getattr(
            dicom,
            "PhotometricInterpretation",
            "MONOCHROME2"
        )
    ).upper()

    is_color = (
        pixel_array.ndim == 3
        and pixel_array.shape[-1] in (3, 4)
    )

    if is_color:

        if pixel_array.shape[-1] == 4:
            pixel_array = pixel_array[:, :, :3]

        pixel_array = _normalize_grayscale(
            pixel_array
        )

        image = Image.fromarray(
            pixel_array,
            mode="RGB"
        )

    else:

        if pixel_array.ndim != 2:
            raise ValueError(
                "Unsupported DICOM pixel dimensions. "
                "Expected a 2D image or an RGB frame."
            )

        # Apply modality rescale or modality LUT.
        try:
            pixel_array = apply_modality_lut(
                pixel_array,
                dicom
            )
        except Exception:
            slope = float(
                getattr(dicom, "RescaleSlope", 1)
            )
            intercept = float(
                getattr(dicom, "RescaleIntercept", 0)
            )

            pixel_array = (
                pixel_array.astype(np.float32) * slope
                + intercept
            )

        # Apply DICOM VOI LUT/window information when available.
        try:
            pixel_array = apply_voi_lut(
                pixel_array,
                dicom
            )
        except Exception:
            pass

        image_array = _normalize_grayscale(
            pixel_array,
            invert=(photometric == "MONOCHROME1")
        )

        image = Image.fromarray(
            image_array,
            mode="L"
        ).convert("RGB")

    # Only non-identifying technical information is returned.
    safe_metadata = {
        "modality": str(
            getattr(dicom, "Modality", "UNKNOWN")
        ),
        "photometric_interpretation": photometric,
        "rows": int(image.height),
        "columns": int(image.width),
        "number_of_frames": number_of_frames,
        "selected_frame": frame_index,
        "source_format": "DICOM"
    }

    return image, safe_metadata


# ==========================================================
# 5. UNIFIED PRIVACY-CONSCIOUS AUDIT LOGGING
# ==========================================================

AUDIT_FIELDS = [
    "timestamp_utc",
    "request_id",
    "modality",
    "source_format",
    "model_name",
    "prediction",
    "confidence_percent",
    "label_scores_json",
    "status",
    "processing_time_ms",
    "error_type"
]


def append_audit_event(
    modality,
    source_format,
    model_name,
    prediction=None,
    confidence_percent=None,
    label_scores=None,
    status="SUCCESS",
    processing_time_ms=None,
    error_type=None,
    request_id=None
):
    """
    Append one standardized event to the shared audit log.

    Never pass patient names, patient IDs, dates of birth,
    accession numbers, image contents or raw error messages.
    """

    request_id = request_id or generate_request_id()

    if label_scores is None:
        label_scores = {}

    record = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(timespec="milliseconds"),

        "request_id": request_id,

        "modality": str(modality),

        "source_format": str(source_format),

        "model_name": str(model_name),

        "prediction": (
            str(prediction)
            if prediction is not None
            else ""
        ),

        "confidence_percent": (
            round(float(confidence_percent), 2)
            if confidence_percent is not None
            else ""
        ),

        "label_scores_json": json.dumps(
            label_scores,
            ensure_ascii=False
        ),

        "status": str(status),

        "processing_time_ms": (
            round(float(processing_time_ms), 3)
            if processing_time_ms is not None
            else ""
        ),

        # Record exception type only, never the raw error message.
        "error_type": (
            str(error_type)
            if error_type
            else ""
        )
    }

    # Use a separate unified log. Existing CSV files remain untouched.
    with open(
        AUDIT_FILE,
        "a+",
        newline="",
        encoding="utf-8"
    ) as file:

        file.seek(0, 2)

        writer = csv.DictWriter(
            file,
            fieldnames=AUDIT_FIELDS
        )

        if file.tell() == 0:
            writer.writeheader()

        writer.writerow(record)

        file.flush()

    return request_id


# ==========================================================
# 6. LIGHTWEIGHT CHESTMNIST VISION TRANSFORMER
# ==========================================================

class ChestMNISTViT(nn.Module):
    """
    Lightweight Vision Transformer for 28x28 grayscale
    ChestMNIST images.

    Output:
        14 independent logits.

    Apply sigmoid to obtain independent label probabilities.
    Do not use softmax for this multi-label task.
    """

    def __init__(
        self,
        image_size=28,
        patch_size=7,
        embed_dim=64,
        num_heads=4,
        depth=2,
        num_classes=14,
        dropout=0.1
    ):

        super().__init__()

        if image_size % patch_size != 0:
            raise ValueError(
                "Image size must be divisible by patch size."
            )

        self.image_size = image_size
        self.patch_size = patch_size
        self.num_classes = num_classes

        self.patch_embedding = nn.Conv2d(
            in_channels=1,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        number_of_patches = (
            image_size // patch_size
        ) ** 2

        self.class_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1,
                number_of_patches + 1,
                embed_dim
            )
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=depth
        )

        self.norm = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            embed_dim,
            num_classes
        )

        nn.init.trunc_normal_(
            self.class_token,
            std=0.02
        )

        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02
        )

    def forward(self, images):

        if images.ndim != 4:
            raise ValueError(
                "Expected input shape [batch, channels, height, width]."
            )

        if images.shape[1] != 1:
            raise ValueError(
                "ChestMNIST ViT expects one grayscale channel."
            )

        if (
            images.shape[2] != self.image_size
            or images.shape[3] != self.image_size
        ):
            raise ValueError(
                f"Expected {self.image_size}x{self.image_size} images."
            )

        patches = self.patch_embedding(images)

        patches = patches.flatten(2).transpose(1, 2)

        class_tokens = self.class_token.expand(
            patches.shape[0],
            -1,
            -1
        )

        tokens = torch.cat(
            [class_tokens, patches],
            dim=1
        )

        tokens = tokens + self.position_embedding

        tokens = self.transformer(tokens)

        representation = self.norm(
            tokens[:, 0]
        )

        representation = self.dropout(
            representation
        )

        return self.classifier(representation)


# ==========================================================
# 7. CHESTMNIST IMAGE PREPROCESSING
# ==========================================================

def preprocess_chestmnist_image(image):
    """
    Convert an image to the exact input format expected
    by the 28x28 ChestMNIST ViT.

    Returns shape:
        [1, 1, 28, 28]
    """

    image = image.convert("L")

    image = image.resize(
        (28, 28),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    tensor = torch.from_numpy(
        array
    ).unsqueeze(0).unsqueeze(0)

    return tensor


# ==========================================================
# 8. MULTI-LABEL PREDICTION
# ==========================================================

def predict_chestmnist(
    model,
    image,
    thresholds,
    device="cpu"
):
    """
    Return independent probabilities and predicted labels.
    """

    if len(thresholds) != len(CHESTMNIST_LABELS):
        raise ValueError(
            "Expected exactly 14 classification thresholds."
        )

    model.eval()

    tensor = preprocess_chestmnist_image(
        image
    ).to(device)

    with torch.no_grad():

        logits = model(tensor)

        probabilities = torch.sigmoid(
            logits
        )[0].cpu().numpy()

    scores = {
        name: round(
            float(probabilities[index]) * 100,
            2
        )
        for index, name in enumerate(
            CHESTMNIST_LABELS
        )
    }

    predictions = [
        name
        for index, name in enumerate(
            CHESTMNIST_LABELS
        )
        if probabilities[index] >= thresholds[index]
    ]

    return {
        "modality": "Chest X-ray",
        "model": "RadiaSense ChestMNIST ViT",
        "task": "14-label multi-label classification",
        "predicted_labels": predictions,
        "class_scores": scores,
        "positive_label_count": len(predictions)
    }
