
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    precision_recall_fscore_support,
    f1_score,
    accuracy_score
)

from radiasense_core import (
    ChestMNISTViT,
    CHESTMNIST_LABELS
)


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "chestmnist.npz"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "radiasense_chestmnist_vit.pth"
METRICS_PATH = OUTPUT_DIR / "chestmnist_metrics.json"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 28
BATCH_SIZE = 128
EPOCHS = 5
LEARNING_RATE = 0.0003
PATIENCE = 2
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


class ChestMNISTDataset(Dataset):

    def __init__(self, images, labels):
        self.images = torch.from_numpy(
            images.astype(np.float32) / 255.0
        ).unsqueeze(1)

        self.labels = torch.from_numpy(
            labels.astype(np.float32)
        )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        return self.images[index], self.labels[index]


def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    with np.load(DATA_PATH) as data:
        required = [
            "train_images", "train_labels",
            "val_images", "val_labels",
            "test_images", "test_labels"
        ]

        for key in required:
            if key not in data:
                raise ValueError(f"Missing dataset array: {key}")

        arrays = {
            key: data[key].copy()
            for key in required
        }

    for split in ["train", "val", "test"]:

        images = arrays[f"{split}_images"]
        labels = arrays[f"{split}_labels"]

        if images.ndim != 3 or images.shape[1:] != (28, 28):
            raise ValueError(f"Invalid {split} image dimensions")

        if labels.ndim != 2 or labels.shape[1] != 14:
            raise ValueError(f"Invalid {split} label dimensions")

        if len(images) != len(labels):
            raise ValueError(f"Image/label count mismatch: {split}")

        if not np.isin(labels, [0, 1]).all():
            raise ValueError(f"Labels must be binary: {split}")

    return arrays


def calculate_pos_weight(labels):

    positives = labels.sum(axis=0)
    negatives = len(labels) - positives

    weights = negatives / np.maximum(positives, 1)

    # Limit extreme weighting for rare labels.
    weights = np.clip(weights, 1.0, 10.0)

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )


def evaluate(model, loader, criterion=None):

    model.eval()

    all_probabilities = []
    all_targets = []
    losses = []

    with torch.no_grad():

        for images, targets in loader:

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            logits = model(images)

            if criterion is not None:
                losses.append(
                    criterion(logits, targets).item()
                )

            probabilities = torch.sigmoid(logits)

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

            all_targets.append(
                targets.cpu().numpy()
            )

    probabilities = np.concatenate(all_probabilities)
    targets = np.concatenate(all_targets).astype(np.int32)

    return (
        probabilities,
        targets,
        float(np.mean(losses)) if losses else None
    )


def choose_thresholds(probabilities, targets):

    thresholds = []

    for label_index in range(14):

        best_threshold = 0.5
        best_f1 = -1.0

        # Select thresholds using validation data only.
        for threshold in np.arange(0.10, 0.91, 0.02):

            predictions = (
                probabilities[:, label_index] >= threshold
            ).astype(np.int32)

            score = f1_score(
                targets[:, label_index],
                predictions,
                zero_division=0
            )

            if score > best_f1:
                best_f1 = score
                best_threshold = float(threshold)

        thresholds.append(best_threshold)

    return thresholds


def calculate_metrics(probabilities, targets, thresholds):

    predictions = (
        probabilities >= np.asarray(thresholds)
    ).astype(np.int32)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            targets,
            predictions,
            average=None,
            zero_division=0
        )
    )

    per_label = {}

    for index, name in enumerate(CHESTMNIST_LABELS):

        per_label[name] = {
            "threshold": float(thresholds[index]),
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
            "true_positive": int(
                np.logical_and(
                    targets[:, index] == 1,
                    predictions[:, index] == 1
                ).sum()
            ),
            "false_positive": int(
                np.logical_and(
                    targets[:, index] == 0,
                    predictions[:, index] == 1
                ).sum()
            ),
            "false_negative": int(
                np.logical_and(
                    targets[:, index] == 1,
                    predictions[:, index] == 0
                ).sum()
            ),
            "true_negative": int(
                np.logical_and(
                    targets[:, index] == 0,
                    predictions[:, index] == 0
                ).sum()
            )
        }

    return {
        "micro_f1": float(
            f1_score(
                targets,
                predictions,
                average="micro",
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                targets,
                predictions,
                average="macro",
                zero_division=0
            )
        ),
        "weighted_f1": float(
            f1_score(
                targets,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),
        "subset_accuracy": float(
            accuracy_score(targets, predictions)
        ),
        "per_label": per_label
    }


def main():

    print("\n========== RADIASENSE CHESTMNIST ViT ==========")
    print("Device:", DEVICE)

    arrays = load_data()

    train_dataset = ChestMNISTDataset(
        arrays["train_images"],
        arrays["train_labels"]
    )

    val_dataset = ChestMNISTDataset(
        arrays["val_images"],
        arrays["val_labels"]
    )

    test_dataset = ChestMNISTDataset(
        arrays["test_images"],
        arrays["test_labels"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = ChestMNISTViT().to(DEVICE)

    pos_weight = calculate_pos_weight(
        arrays["train_labels"]
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01
    )

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    training_start = time.perf_counter()

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0.0

        for images, targets in train_loader:

            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, targets)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)

        _, _, val_loss = evaluate(
            model,
            val_loader,
            criterion
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Validation loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= PATIENCE:
            print("Early stopping.")
            break

    training_time = time.perf_counter() - training_start

    if best_state is None:
        raise RuntimeError("No valid model checkpoint was produced.")

    model.load_state_dict(best_state)
    model.eval()

    # Select each label's threshold using validation only.
    val_probabilities, val_targets, _ = evaluate(
        model,
        val_loader
    )

    thresholds = choose_thresholds(
        val_probabilities,
        val_targets
    )

    # Final evaluation on untouched test split.
    test_probabilities, test_targets, _ = evaluate(
        model,
        test_loader
    )

    # Benchmark inference separately.
    sample = torch.zeros(
        1, 1, IMAGE_SIZE, IMAGE_SIZE,
        device=DEVICE
    )

    with torch.no_grad():
        for _ in range(10):
            model(sample)

        latency_start = time.perf_counter()

        for _ in range(100):
            model(sample)

        latency_ms = (
            time.perf_counter() - latency_start
        ) * 1000 / 100

    test_metrics = calculate_metrics(
        test_probabilities,
        test_targets,
        thresholds
    )

    checkpoint = {
        "architecture": "ChestMNISTViT",
        "model_state_dict": model.state_dict(),
        "labels": CHESTMNIST_LABELS,
        "thresholds": thresholds,
        "image_size": IMAGE_SIZE,
        "patch_size": 7,
        "embed_dim": 64,
        "heads": 4,
        "depth": 2
    }

    torch.save(checkpoint, MODEL_PATH)

    metrics = {
        "architecture": "Vision Transformer",
        "task": "14-label multi-label chest X-ray classification",
        "dataset": "MedMNIST ChestMNIST",
        "device": str(DEVICE),
        "training_images": len(train_dataset),
        "validation_images": len(val_dataset),
        "testing_images": len(test_dataset),
        "epochs_configured": EPOCHS,
        "training_time_seconds": float(training_time),
        "validation_loss": float(best_val_loss),
        "average_inference_ms_per_image": float(latency_ms),
        "threshold_selection": "Per-label F1 optimized on validation split",
        "test_metrics": test_metrics
    }

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=4),
        encoding="utf-8"
    )

    print("\n========== HELD-OUT TEST RESULTS ==========")
    print("Micro F1:", test_metrics["micro_f1"])
    print("Macro F1:", test_metrics["macro_f1"])
    print("Weighted F1:", test_metrics["weighted_f1"])
    print("Subset accuracy:", test_metrics["subset_accuracy"])
    print("Inference ms/image:", latency_ms)

    print("\nPer-label results:")

    for name, values in test_metrics["per_label"].items():

        print(
            f"{name:22s} "
            f"P={values['precision']:.3f} "
            f"R={values['recall']:.3f} "
            f"F1={values['f1']:.3f} "
            f"Support={values['support']}"
        )

    print("\nSaved model:", MODEL_PATH)
    print("Saved metrics:", METRICS_PATH)
    print("\nViT training and test evaluation completed.")


if __name__ == "__main__":
    main()
