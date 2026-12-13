# RadiaSense

## AI-Powered Medical Imaging Analysis and Educational Assistant

RadiaSense is an educational AI project demonstrating medical image classification, explainability, multi-label prediction, DICOM processing, and privacy-conscious prediction auditing.

The platform combines a Streamlit interface with a FastAPI backend to demonstrate experimental deep learning workflows for brain MRI and chest X-ray images.

## Live Application

- **Streamlit Application:** https://radiasense-medical-ai.streamlit.app/
- **FastAPI Backend:** https://radiasense-api.onrender.com
- **Interactive API Documentation:** https://radiasense-api.onrender.com/docs
- **API Health Check:** https://radiasense-api.onrender.com/health
- **Prediction Audit History:** https://radiasense-api.onrender.com/audit?limit=10

## Features

- Brain MRI classification using ResNet18 (four categories).
- Grad-CAM visual explanations for MRI predictions.
- Binary chest X-ray classification using ResNet18.
- 14-label ChestMNIST classification using Vision Transformer.
- DICOM image upload support with modality validation.
- Template-based educational MRI reports.
- Model performance dashboards and evaluation metrics.
- FastAPI backend with dedicated prediction endpoints.
- Lazy model loading and unloading to reduce retained memory usage.
- Centralized, privacy-conscious prediction audit logging.
- Interactive Streamlit interface.

## Technology Stack

Python, PyTorch, Torchvision, ResNet18, Vision Transformer, Streamlit, FastAPI, Scikit-learn, Grad-CAM, Pandas, NumPy, Matplotlib, Pydicom and Docker.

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
- Subset Accuracy: 22.17%
- Average inference time: 1.19 ms

These are recorded evaluation results, not evidence of clinical performance. The ChestMNIST model has limited predictive performance and is experimental.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | API health and model loading status |
| GET | `/metrics` | MRI model metrics |
| GET | `/xray-metrics` | X-ray model metrics |
| GET | `/chestmnist-metrics` | ChestMNIST metrics |
| GET | `/audit` | Prediction audit history |
| POST | `/predict` | Brain MRI prediction |
| POST | `/predict-xray` | Binary chest X-ray prediction |
| POST | `/predict-multilabel` | 14-label ChestMNIST prediction |

## Installation and Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/kavanambennur26/RadiaSense.git
cd RadiaSense
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the FastAPI backend

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

### 5. Run the Streamlit application

```powershell
streamlit run cloud/streamlit_app.py
```

## Deployment Architecture

- **Frontend:** Streamlit Community Cloud.
- **Backend:** Render Web Service.
- **API Framework:** FastAPI.
- **Model Framework:** PyTorch.
- **Containerization:** Docker.
- **Source Control:** GitHub.

The backend uses lazy loading to load models when predictions are requested and release model references after inference. This reduces retained model memory but does not guarantee that every workload will fit within the memory limits of a free hosting instance.

## Limitations and Disclaimer

- RadiaSense is an educational prototype, not a clinically validated diagnostic system.
- Predictions may be incorrect and must not be treated as confirmed medical findings.
- Model confidence scores do not represent clinical certainty.
- Educational reports are template-generated, not radiologist-authored.
- No clinical deployment or regulatory approval is claimed.
- The ChestMNIST model has limited predictive performance and is experimental.
- This project does not replace professional medical evaluation.

## Author

**Kavana Bennur**

GitHub: https://github.com/kavanambennur26

Repository: https://github.com/kavanambennur26/RadiaSense