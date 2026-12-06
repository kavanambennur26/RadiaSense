
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support
)

from PIL import Image
import matplotlib.pyplot as plt


# ================= CONFIGURATION =================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "Training"
TEST_DIR = BASE_DIR / "Testing"

MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "radiasense_resnet18.pth"

IMAGE_SIZE = 160
BATCH_SIZE = 16
EPOCHS = 5
LEARNING_RATE = 0.0001

DEVICE = torch.device("cpu")

torch.manual_seed(42)
np.random.seed(42)


# ================= IMAGE TRANSFORMS =================

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(8),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ================= RESNET18 MODEL =================

def create_model(num_classes):

    print("\nLoading ImageNet-pretrained ResNet18...")

    weights = ResNet18_Weights.DEFAULT

    model = torchvision.models.resnet18(
        weights=weights
    )

    # Freeze the original pretrained backbone.
    for parameter in model.parameters():
        parameter.requires_grad = False

    # Fine-tune the final residual block.
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True

    # Replace the final classification layer.
    model.fc = nn.Linear(
        model.fc.in_features,
        num_classes
    )

    return model.to(DEVICE)


# ================= GRAD-CAM =================

def generate_gradcam(model, image_path, class_names):

    model.eval()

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

    original_image = Image.open(image_path).convert("RGB")

    image_tensor = test_transform(original_image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    model.zero_grad()

    output = model(image_tensor)

    predicted_class = output.argmax(dim=1).item()

    score = output[0, predicted_class]
    score.backward()

    feature_maps = activations[0]
    grads = gradients[0]

    weights = grads.mean(dim=(2, 3), keepdim=True)

    cam = (weights * feature_maps).sum(dim=1, keepdim=True)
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

    forward_handle.remove()
    backward_handle.remove()

    # Save original image and Grad-CAM overlay.
    original_resized = original_image.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    original_array = np.asarray(original_resized)

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.imshow(original_array)
    plt.title("Original MRI")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(original_array)
    plt.imshow(cam, cmap="jet", alpha=0.45)
    plt.title(
        "Grad-CAM: " + class_names[predicted_class]
    )
    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "gradcam_example.png",
        dpi=150
    )

    plt.close()

    return class_names[predicted_class]


# ================= MAIN TRAINING =================

def main():

    print("\n========== RADIASENSE RESNET18 ==========\n")

    if not TRAIN_DIR.exists() or not TEST_DIR.exists():
        raise FileNotFoundError(
            "Training or Testing folder is missing."
        )

    train_data = datasets.ImageFolder(
        TRAIN_DIR,
        transform=train_transform
    )

    test_data = datasets.ImageFolder(
        TEST_DIR,
        transform=test_transform
    )

    if train_data.classes != test_data.classes:
        raise ValueError(
            "Training and testing classes do not match."
        )

    class_names = train_data.classes

    print("Classes:", class_names)
    print("Training images:", len(train_data))
    print("Testing images:", len(test_data))

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    test_loader = DataLoader(
        test_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # Create transfer-learning model.
    model = create_model(len(class_names))

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(
            lambda p: p.requires_grad,
            model.parameters()
        ),
        lr=LEARNING_RATE
    )

    # ================= TRAINING =================

    start_time = time.time()

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        epoch_loss = total_loss / len(train_loader)
        epoch_accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {epoch_loss:.4f} "
            f"Accuracy: {epoch_accuracy:.2f}%"
        )

    training_time = time.time() - start_time

    # ================= TEST EVALUATION =================

    model.eval()

    all_predictions = []
    all_labels = []

    inference_times = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(DEVICE)

            batch_start = time.perf_counter()

            outputs = model(images)

            elapsed = time.perf_counter() - batch_start

            inference_times.append(
                elapsed * 1000 / images.size(0)
            )

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(labels.numpy())

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            average="macro",
            zero_division=0
        )
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions
    )

    average_latency = float(np.mean(inference_times))

    # ================= SAVE MODEL =================

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "image_size": IMAGE_SIZE,
            "architecture": "ResNet18",
            "pretrained": True
        },
        MODEL_PATH
    )

    # ================= SAVE METRICS =================

    metrics = {
        "architecture": "ResNet18",
        "pretrained": True,
        "accuracy": float(accuracy),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "training_time_seconds": float(training_time),
        "average_inference_ms_per_image": average_latency,
        "training_images": len(train_data),
        "testing_images": len(test_data),
        "epochs": EPOCHS,
        "class_names": class_names,
        "classification_report": report,
        "confusion_matrix": matrix.tolist()
    }

    with open(
        OUTPUT_DIR / "metrics.json",
        "w"
    ) as file:
        json.dump(metrics, file, indent=4)

    # ================= CONFUSION MATRIX =================

    plt.figure(figsize=(8, 6))

    plt.imshow(matrix, cmap="Blues")

    plt.title("ResNet18 MRI Classification")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")

    plt.xticks(
        range(len(class_names)),
        class_names,
        rotation=30
    )

    plt.yticks(
        range(len(class_names)),
        class_names
    )

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(
                j,
                i,
                matrix[i, j],
                ha="center",
                va="center"
            )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # ================= GRAD-CAM EXAMPLE =================

    example_path, _ = test_data.samples[0]

    predicted_class = generate_gradcam(
        model,
        example_path,
        class_names
    )

    # ================= FINAL RESULTS =================

    print("\n========== RESNET18 TEST RESULTS ==========")

    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-score:  {f1 * 100:.2f}%")

    print(
        f"Average inference: "
        f"{average_latency:.2f} ms/image"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )
    )

    print("\nGrad-CAM predicted class:", predicted_class)

    print("\nSaved model:", MODEL_PATH)
    print("Saved metrics:", OUTPUT_DIR / "metrics.json")
    print("Saved confusion matrix:", OUTPUT_DIR / "confusion_matrix.png")
    print("Saved Grad-CAM:", OUTPUT_DIR / "gradcam_example.png")

    print("\nRadiaSense training completed!")


if __name__ == "__main__":
    main()
