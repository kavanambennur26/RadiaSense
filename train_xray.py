
from pathlib import Path
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

# ---------------- CONFIGURATION ----------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
EPOCHS = 5
IMAGE_SIZE = 160

DATA_PATH = Path("data/pneumoniamnist.npz")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

print("Device:", DEVICE)
print("Loading PneumoniaMNIST dataset...")

data = np.load(DATA_PATH)

def prepare_images(images, labels):
    images = torch.tensor(images, dtype=torch.float32)
    images = images.unsqueeze(1) / 255.0

    # Convert grayscale images to 3 channels.
    images = images.repeat(1, 3, 1, 1)

    images = nn.functional.interpolate(
        images,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False,
    )

    labels = torch.tensor(labels.reshape(-1), dtype=torch.long)

    return TensorDataset(images, labels)


train_ds = prepare_images(data["train_images"], data["train_labels"])
val_ds = prepare_images(data["val_images"], data["val_labels"])
test_ds = prepare_images(data["test_images"], data["test_labels"])

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True
)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

# ---------------- MODEL ----------------

print("Loading pretrained ResNet18...")

model = models.resnet18(weights=None)

weights_path = (
    Path.home()
    / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
)

if weights_path.exists():
    model.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    print("ImageNet pretrained weights loaded.")
else:
    print("Pretrained weights unavailable. Training from scratch.")

# Freeze early layers to reduce CPU training time.
for param in model.parameters():
    param.requires_grad = False

for param in model.layer4.parameters():
    param.requires_grad = True

model.fc = nn.Linear(model.fc.in_features, 2)

for param in model.fc.parameters():
    param.requires_grad = True

model = model.to(DEVICE)

# Account for class imbalance.
counts = np.bincount(data["train_labels"].reshape(-1))
class_weights = len(data["train_labels"]) / (2 * counts)

criterion = nn.CrossEntropyLoss(
    weight=torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
)

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=0.0003,
)

# ---------------- TRAINING ----------------

best_val_loss = float("inf")
best_model_path = MODEL_DIR / "radiasense_xray_resnet18.pth"

print("\nStarting X-ray model training...")

start_time = time.time()

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)

    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    train_loss /= len(train_ds)
    val_loss /= len(val_ds)
    val_accuracy = correct / total

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)

# ---------------- TEST EVALUATION ----------------

print("\nEvaluating best model on held-out test set...")

model.load_state_dict(
    torch.load(best_model_path, map_location=DEVICE, weights_only=True)
)
model.eval()

y_true = []
y_pred = []

inference_times = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)

        batch_start = time.perf_counter()
        outputs = model(images)
        elapsed = time.perf_counter() - batch_start

        inference_times.append(elapsed / images.size(0) * 1000)

        predictions = outputs.argmax(1).cpu().numpy()

        y_true.extend(labels.numpy())
        y_pred.extend(predictions)

metrics = {
    "model": "ResNet18 PneumoniaMNIST",
    "test_accuracy": accuracy_score(y_true, y_pred),
    "test_precision_macro": precision_score(
        y_true, y_pred, average="macro", zero_division=0
    ),
    "test_recall_macro": recall_score(
        y_true, y_pred, average="macro", zero_division=0
    ),
    "test_f1_macro": f1_score(
        y_true, y_pred, average="macro", zero_division=0
    ),
    "average_inference_ms_per_image": float(np.mean(inference_times)),
    "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    "class_names": ["Normal", "Pneumonia"],
}

with open(OUTPUT_DIR / "xray_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nTEST RESULTS")
print(json.dumps(metrics, indent=4))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Normal", "Pneumonia"],
        zero_division=0,
    )
)

print("\nTraining time:", round(time.time() - start_time, 2), "seconds")
print("Model saved:", best_model_path)
