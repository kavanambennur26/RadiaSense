# RadiaSense

## AI-Powered Medical Imaging Analysis and Educational Assistant

RadiaSense is an educational AI project demonstrating medical image classification, explainability, multi-label prediction, and prediction auditing.

## Features
- Brain MRI classification using ResNet18 (four categories).
- Grad-CAM visual explanations for MRI predictions.
- Binary chest X-ray classification using ResNet18.
- 14-label ChestMNIST classification using Vision Transformer.
- Template-based educational reports.
- Model performance dashboard.
- DICOM image upload support with modality validation.
- FastAPI backend and centralized audit history.
- Interactive Streamlit interface.

## Technology Stack
Python, PyTorch, Torchvision, ResNet18, Vision Transformer, Streamlit, FastAPI, Scikit-learn, Grad-CAM, Pandas, NumPy, Matplotlib and Pydicom.

## Model Evaluation

### Brain MRI — ResNet18
- Accuracy: 97.79%
- Macro Precision: 97.78%
- Macro Recall: 97.59%
- Macro F1: 97.62%
- Average inference time: 22.38 ms

### Chest X-ray — ResNet18
- Accuracy: 90.06%
- Average inference time: 12.95 ms

### ChestMNIST — Vision Transformer
- Micro F1: 23.20%
- Macro F1: 15.29%
- Weighted F1: 23.67%
- Subset accuracy: 22.17%
- Average inference time: 1.19 ms

These are recorded evaluation results, not evidence of clinical performance. The ChestMNIST model has limited predictive performance and is experimental.

## Installation

Clone the repository:

```bash
git clone https://github.com/kavanambennur26/RadiaSense.git
cd RadiaSense
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8001

Then run:

```powershell
Get-Content .\README.md -Tail 8


## Limitations and Disclaimer

- RadiaSense is an educational prototype, not a clinically validated diagnostic system.
- Predictions may be incorrect and must not be treated as confirmed medical findings.
- Educational reports are template-generated, not radiologist-authored.
- No clinical deployment or regulatory approval is claimed.
- This project does not replace professional medical evaluation.

## Author

Kavana Bennur

GitHub: https://github.com/kavanambennur26
