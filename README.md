
# RetinaAI

### Explainable Multi-Class Retinal Disease Classification Using Swin Transformer

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Model%20Hosting-FFD21E)
![Models](https://img.shields.io/badge/Models-7-blue)
![Classes](https://img.shields.io/badge/Classes-9-purple)
![Tests](https://img.shields.io/badge/Regression%20Suites-10%2F10-success)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

---

## Overview

RetinaAI is an explainable deep learning research framework
for multi-class retinal disease classification using
color fundus images.

The project investigates convolutional neural networks,
vision transformers, regularized Swin Transformer training,
cross-dataset generalization, and Grad-CAM explainability.

It combines a complete machine learning research pipeline
with an interactive full-stack web application supporting
image classification, visual explanations, comparative
research analytics, and downloadable research reports.

Seven trained models are supported through a SHA-256
verified hybrid model-loading architecture with local
inference and authorized private Hugging Face retrieval.

> **Research Use Only:** RetinaAI is not a clinically
> validated diagnostic system or medical device. It must
> not be used for diagnosis, screening, treatment, or
> clinical decision-making.

---

## Key Highlights

| Feature | Achievement |
|---|---|
| Classification categories | 9 |
| Comparative model experiments | 7 |
| Original internal dataset | 5,335 images |
| Final cleaned dataset | 4,362 images |
| Internal test dataset | 655 images |
| Primary external evaluation | 4,615 images |
| Highest internal accuracy | 86.26% |
| Highest internal macro F1-score | 85.88% |
| Explainability | Grad-CAM |
| Inference weight format | FP32 Safetensors |
| Privately hosted models | 7 |
| Remote model artifacts verified | 21/21 |
| Exact reference logit matches | 7/7 |
| Application regression suites | 10/10 passed |
| Reported regression checks | 135/135 passed |

---

## Documentation

| Document | Description |
|---|---|
| [System Architecture](docs/ARCHITECTURE.md) | Application architecture and model-loading workflows |
| [Research Methodology](docs/RESEARCH_METHODOLOGY.md) | Dataset preparation, training and evaluation methods |
| [Research Results](docs/RESEARCH_RESULTS.md) | Model comparisons, statistical analysis and findings |
| [Installation Guide](docs/INSTALLATION.md) | Environment setup and application configuration |
| [API Reference](docs/API_REFERENCE.md) | Backend endpoints and request specifications |
| [Security and Privacy](docs/SECURITY.md) | Implemented security controls and limitations |
| [Testing and Validation](docs/TESTING.md) | Model verification, reproducibility and regression testing |
| [Third-Party Attributions](docs/ATTRIBUTIONS.md) | Dataset, software and pretrained model references |
| [Distribution Notice](NOTICE.md) | Current licensing and distribution status |

## Key Features

### Retinal Image Classification

- Nine-class retinal image classification.
- Seven independently trained model experiments.
- Interactive model selection.
- Automated retinal image preprocessing.
- Class probability visualization.
- CPU-compatible inference.
- Memory-efficient single-model loading.

### Explainable Artificial Intelligence

- Grad-CAM visualization for both Swin Transformer models.
- Predicted-class and alternate-class explanations.
- Adjustable heatmap overlay opacity.
- Downloadable visual explanations.
- Research evaluation of explanation faithfulness.

### Research Analytics

- Internal and external model comparisons.
- Accuracy, precision, recall, and F1-score analysis.
- Confusion matrices.
- ROC curves.
- Training and validation curves.
- Statistical comparison of model performance.
- Inference performance benchmarks.
- Explainability evaluation results.

### Full-Stack Web Application

- FastAPI backend.
- Responsive HTML, CSS, and JavaScript frontend.
- User registration and authentication.
- Argon2id password hashing.
- Server-side session management.
- Optional analysis history.
- Account-level history ownership checks.
- Classification and Grad-CAM PDF reports.

### Model Hosting and Reproducibility

- Local-only inference mode.
- Optional Hugging Face hybrid mode.
- Local model priority.
- Revision-pinned remote model retrieval.
- SHA-256 model artifact verification.
- Strict model state dictionary loading.
- Safetensors-based weight storage.
- Reference inference equivalence testing.

---


## System Architecture

```mermaid
flowchart TD
    U["User"] --> F["HTML, CSS and JavaScript Frontend"]
    F --> A["FastAPI Application"]

    A --> S["Authentication and Security"]
    S --> DB[("SQLite Database")]

    A --> P["Prediction API"]
    A --> E["Explainability API"]
    A --> R["Research Analytics API"]
    A --> PDF["PDF Report API"]
    A --> H["Analysis History API"]

    H --> DB
    R --> RD["Aggregate Research Data"]

    P --> PP["Retinal Image Preprocessing"]
    E --> PP
    PDF --> PP

    PP --> MS["Shared Model Service"]
    MS --> MR["Hybrid Model Registry"]

    MR --> L["Local Model Artifacts"]
    MR --> HF["Private Hugging Face Repository"]

    L --> V["SHA-256 Verification"]
    HF --> V

    V --> M["PyTorch Model Inference"]

    M --> C["Nine-Class Predictions"]
    M --> G["Grad-CAM for Swin Models"]
```


## Supported Classification Categories

| Label | Category |
|---:|---|
| 0 | Central Serous Chorioretinopathy (CSCR) |
| 1 | Diabetic Retinopathy |
| 2 | Disc Edema |
| 3 | Glaucoma |
| 4 | Healthy |
| 5 | Macular Scar |
| 6 | Myopia |
| 7 | Retinal Detachment |
| 8 | Retinitis Pigmentosa |

The predicted classes represent experimental model outputs
and must not be interpreted as medical diagnoses.

---

## Dataset Preparation

The internal dataset is derived from the Eye Disease
Image Dataset published on Mendeley Data.

Only the original image collection was used.

### Data Cleaning

The data preparation pipeline includes:

- Image readability verification.
- Exact duplicate detection using SHA-256.
- Conflicting-label exclusion.
- Redundant image removal.
- Perceptual hash similarity analysis.
- Structural similarity verification.
- Near-duplicate grouping.
- Exclusion of the Pterygium category.
- Similarity-group-aware dataset splitting.

| Dataset stage | Images |
|---|---:|
| Original image collection | 5,335 |
| Excluded images | 973 |
| Final cleaned dataset | 4,362 |

### Dataset Distribution

| Split | Images | Percentage |
|---|---:|---:|
| Training | 3,058 | 70.11% |
| Validation | 649 | 14.88% |
| Internal testing | 655 | 15.02% |
| Total | 4,362 | 100% |

Percentages are rounded independently.

Exact image hashes and similarity-group identifiers were
checked for overlap between dataset splits.

Patient-level independence could not be established
because patient identifiers were unavailable.

### Final Class Distribution

![Final Class Distribution](results/plots/final_class_distribution.png)

### Dataset Cleaning Impact

![Dataset Cleaning Impact](results/plots/cleaning_impact.png)

### Dataset Split Distribution

![Dataset Split Distribution](results/plots/split_distribution.png)

---

## Model Architectures

| Model | Parameters | Input Size | Best Epoch |
|---|---:|---:|---:|
| Custom CNN | 422,953 | 224 x 224 | 24 |
| MobileNetV2 | 2,235,401 | 224 x 224 | 17 |
| InceptionV3 | 21,804,009 | 299 x 299 | 13 |
| ResNet50 | 23,526,473 | 224 x 224 | 22 |
| Vision Transformer | 85,805,577 | 224 x 224 | 24 |
| Standard Swin-Tiny | 27,526,275 | 224 x 224 | 14 |
| Regularized Swin-Tiny | 27,526,275 | 224 x 224 | 18 |

The regularized Swin experiment is identified internally
as EXP07_swin_tiny_improved.

---

## Training Methodology

The comparative experiments were trained using PyTorch
in Google Colab and Kaggle GPU environments.

Training used a maximum of 25 epochs with early stopping
based on validation performance.

### Regularized Swin Configuration

| Parameter | Standard Swin | Regularized Swin |
|---|---:|---:|
| Learning rate | 0.0001 | 0.0001 |
| Dropout | 0.3 | 0.5 |
| Weight decay | 0.0001 | 0.001 |
| Class-weighted loss | No | Yes |
| Label smoothing | 0.0 | 0.1 |
| Batch size | 16 | 16 |
| Random seed | 42 | 42 |

The regularized experiment investigates the combined
effect of training and loss configuration changes while
retaining the same Swin Transformer backbone.

Individual regularization components were not evaluated
through separate ablation experiments.

---

## Internal Evaluation Results

Evaluation was conducted on 655 held-out retinal images.

| Model | Accuracy (%) | Macro F1 (%) | Macro ROC-AUC |
|---|---:|---:|---:|
| Custom CNN | 69.16 | 50.57 | 0.9246 |
| MobileNetV2 | 82.44 | 79.38 | 0.9720 |
| InceptionV3 | 85.80 | 85.86 | 0.9842 |
| ResNet50 | 85.65 | 84.92 | 0.9806 |
| Vision Transformer | 83.97 | 82.82 | 0.9786 |
| Standard Swin | **86.26** | 84.81 | **0.9877** |
| Regularized Swin | 86.11 | **85.88** | 0.9670 |

### Key Findings

- Standard Swin achieved the highest observed internal
  accuracy and macro ROC-AUC.
- Regularized Swin achieved the highest observed
  internal macro F1-score.
- InceptionV3 demonstrated competitive performance.
- Paired bootstrap analysis did not establish statistically
  significant internal superiority of regularized Swin
  over standard Swin or InceptionV3.

---

## External Generalization Evaluation

Independent external evaluation was conducted using
ODIR-5K.

The primary external cohort contained 4,615 images
across four compatible reference categories:

- Diabetic Retinopathy
- Glaucoma
- Healthy
- Myopia

All nine output classes were retained during external
inference.

| Model | Accuracy (%) | Macro F1 (%) |
|---|---:|---:|
| Custom CNN | 10.57 | 11.56 |
| MobileNetV2 | **26.78** | 24.65 |
| InceptionV3 | 26.61 | **27.31** |
| ResNet50 | 24.40 | 24.56 |
| Vision Transformer | 18.31 | 19.34 |
| Standard Swin | 21.37 | 23.58 |
| Regularized Swin | 23.19 | 24.35 |

### External Evaluation Findings

- All evaluated models demonstrated substantial
  cross-dataset performance degradation.
- All seven models performed below the external
  majority-class accuracy baseline of 60.78%.
- Regularized Swin improved external accuracy relative
  to standard Swin by approximately 1.82 percentage points.
- The corresponding external macro F1-score improvement
  was not statistically significant.
- Overall generalization superiority was not established.

These findings highlight the importance of external
validation and dataset distribution differences in
medical imaging research.

---

## Grad-CAM Explainability

Grad-CAM is supported for:

- Standard Swin Transformer.
- Regularized Swin Transformer.

Target layer:

```text
layers.3.blocks.1.norm1
```

The native activation map has a spatial resolution
of 7 x 7 and is interpolated to the model input
resolution.

The explainability investigation includes:

- Qualitative activation map analysis.
- Background activation measurement.
- Perturbation-based deletion evaluation.
- Comparison of explanation faithfulness.

The regularized Swin experiment did not consistently
demonstrate superior explanation faithfulness.

Grad-CAM heatmaps are not clinically validated lesion
localization masks.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming language | Python |
| Deep learning | PyTorch, TorchVision, timm |
| Image processing | OpenCV, Pillow |
| Data analysis | NumPy, Pandas, Scikit-learn |
| Explainability | Grad-CAM |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Authentication | pwdlib, Argon2id |
| PDF generation | ReportLab |
| Model storage | Safetensors |
| Model hosting | Hugging Face Hub |
| Alternative interface | Streamlit, Plotly |
| Development | VS Code |
| GPU training | Google Colab, Kaggle |
| Version control | Git |

---

## Repository Structure

```text
Retinal-Disease-Classification/
|
|-- app/                         # Optional Streamlit interface
|-- configs/                     # Model and training configurations
|-- docs/                        # Project documentation
|-- results/
|   `-- plots/                   # Approved aggregate visualizations
|-- src/
|   |-- model.py                 # Model factory
|   |-- model_registry.py        # Hybrid model registry
|   |-- hf_model_store.py        # Hugging Face integration
|   |-- preprocessing.py         # Retinal image preprocessing
|   |-- inference.py             # Prediction engine
|   |-- explainability.py        # Explanation engine
|   |-- train.py                 # Training pipeline
|   `-- evaluate.py              # Model evaluation
|-- tests/                       # ML pipeline verification
|-- webapp/
|   |-- api/                     # FastAPI endpoints
|   |-- core/                    # Application services
|   |-- data/                    # Aggregate research data
|   |-- frontend/                # HTML pages
|   |-- static/                  # CSS, JavaScript, and assets
|   |-- tests/                   # Application integration tests
|   `-- main.py                  # FastAPI entry point
|-- requirements.txt
|-- requirements-research.txt
|-- requirements-dev.txt
|-- requirements-streamlit.txt
|-- .gitignore
`-- README.md
```

Raw datasets, model weights, runtime databases, private
notebooks, credentials, and local backup archives are
not distributed with the source repository.

---

## Installation

### Prerequisites

- Python 3.13.7
- Git
- Sufficient disk space for dependencies and model weights
- Authorized access to the private model repository,
  or separately supplied verified local model artifacts

The application has been verified on Windows using
CPU-only inference.

### 1. Create a Virtual Environment

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Prepare pip

```powershell
python -m pip install --upgrade pip==26.3
```

### 3. Install CPU PyTorch

```powershell
python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install Application Dependencies

```powershell
python -m pip install -r requirements.txt --index-url https://pypi.org/simple --timeout 60 --retries 5
```

### 5. Verify Dependency Consistency

```powershell
python -m pip check
```

---

## Model Configuration

### Local Inference Mode

Local-only loading is the default configuration.

Each model directory must contain:

```text
models/inference/<experiment>/
    model.safetensors
    model_config.json
    export_verification.json
```

Model files are verified against the trusted model manifest.

```powershell
$env:RETINAAI_ALLOW_REMOTE="0"
```

### Hybrid Model Mode

Authorized users can enable Hugging Face model retrieval.

Authenticate locally:

```powershell
hf auth login
```

Enable hybrid loading:

```powershell
$env:RETINAAI_ALLOW_REMOTE="1"
```

The application uses:

- Verified local models when available.
- Private Hugging Face model artifacts otherwise.
- Revision-pinned downloads.
- Cached model files.
- SHA-256 verification before model loading.

Remote-enabled discovery requires Hugging Face connectivity.

Access credentials must never be committed to source control.

---


## Environment Configuration

| Variable | Purpose | Default |
|---|---|---|
| `RETINAAI_ALLOW_REMOTE` | Enable hybrid model loading | `0` |
| `RETINAAI_MODEL_ROOT` | Override local model directory | `models/inference` |
| `RETINAAI_HF_REVISION` | Override pinned Hugging Face revision | Verified model commit |
| `RETINAAI_ENV` | Application environment | `development` |
| `RETINAAI_ORIGIN` | Permitted application origin | `http://127.0.0.1:8000` |
| `RETINAAI_SECURE_COOKIE` | Enable secure session cookies | `0` in development, `1` in production |
| `HF_TOKEN` | Authorized Hugging Face access credential | Not configured |

Local development defaults to local-only model loading.

Production deployment requires HTTPS, secure session
cookies, an explicitly configured application origin,
protected credentials, and additional security validation.

Never commit access tokens or production credentials.
--

## Run the FastAPI Application

```powershell
python -m uvicorn webapp.main:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000
```

Application workflow:

1. Create an account or log in.
2. Open retinal image analysis.
3. Upload a suitable non-identifiable research image.
4. Select one of the seven available models.
5. Generate classification results.
6. Generate Grad-CAM explanations for supported models.
7. Download a research PDF report.
8. Optionally save analysis history.
9. Explore comparative research analytics.

---

## Additional Dependency Groups

### Research Environment

```powershell
python -m pip install -r requirements-research.txt
```

### Development and Testing

```powershell
python -m pip install -r requirements-dev.txt
```

### Optional Streamlit Interface

```powershell
python -m pip install -r requirements-streamlit.txt
```

The Streamlit interface may require additional local
research artifacts not included in this repository.

GPU training requires a separately configured compatible
PyTorch GPU environment.

---

## API Overview

| Method | Endpoint | Purpose |
|---|---|---|
| POST | /api/auth/register | User registration |
| POST | /api/auth/login | User authentication |
| GET | /api/auth/me | Session information |
| POST | /api/auth/logout | Session revocation |
| GET | /api/models | Available model information |
| POST | /api/predict | Retinal image classification |
| POST | /api/gradcam | Visual explanation generation |
| POST | /api/reports/generate | Research PDF generation |
| GET | /api/history | Saved analysis history |
| GET | /api/history/{id}/image | Retrieve a saved image |
| DELETE | /api/history/{id} | Delete a saved analysis |
| GET | /api/research/overview | Research summary |
| GET | /api/research/comparison | Model comparison |
| GET | /api/research/statistics | Statistical analysis |
| GET | /api/research/explainability | Explainability evaluation |
| GET | /api/research/benchmark | Inference benchmarks |
| GET | /api/research/classwise | Classwise metrics |

Protected application endpoints require authentication.

---

## Testing and Validation

The application was verified using both its original
development environment and a freshly installed
Windows validation environment.

### Model Verification

```powershell
python -m webapp.core.model_service
```

### Reference Inference Verification

```powershell
python -m tests.test_hybrid_registry
```

The reference inference test requires the original
local model artifacts and verification tensors,
which are not distributed through GitHub.

### Full Application Regression

```powershell
python -m webapp.tests.run_regression
```

The regression pipeline requires the development
dependencies, verified model artifacts, and any
local test fixtures referenced by the test modules.

| Test Suite | Status |
|---|---|
| Analysis History | Passed |
| Authentication | Passed |
| Prediction API | Passed |
| Grad-CAM API | Passed |
| Research Analytics API | Passed |
| PDF Report API | Passed |
| Authentication Security | Passed |
| Upload Security | Passed |
| Privacy and Session Security | Passed |
| Resource Management | Passed |

Latest verified result:

- Regression suites: 10/10
- Reported checks in passed suites: 135/135
- Failed suites: 0
- Reference inference models: 7/7
- Maximum observed reference logit difference: 0.0

These are software verification results, not measures of
clinical safety or medical classification accuracy.

---

## Security and Privacy

The development application implements:

- Argon2id password hashing.
- Server-side session management.
- Session expiration and revocation.
- HttpOnly session cookies.
- Authentication rate limiting.
- Cross-origin request protection.
- Request size limits.
- Upload validation.
- Account-specific history access controls.
- Optional image retention.
- Security response headers.
- Shared model resource management.

Image storage is disabled by default and requires
an explicit saving choice.

The local SQLite image store is not encrypted by the
application, and deletion does not guarantee secure
physical erasure.

Production security hardening and deployment validation
remain outstanding.

Do not upload identifiable patient images or sensitive
clinical records.

---

## Research Limitations

- Substantial external generalization degradation.
- Class imbalance in the internal dataset.
- Unestablished patient-level independence.
- Unestablished clinical annotation equivalence.
- No independent multi-seed training evaluation.
- No individual regularization ablation study.
- Uncalibrated clinical risk probabilities.
- Limited Grad-CAM spatial resolution.
- No clinically validated lesion localization.
- Exact upstream pretrained checkpoint revisions
  were not retained in the original experiment records.
- No established clinical validity.

---

## Future Work

- Multi-center and patient-aware external validation.
- Domain adaptation and generalization improvement.
- Independent training repetitions.
- Regularization ablation experiments.
- Model probability calibration.
- Improved explanation faithfulness evaluation.
- Production deployment validation.
- Research manuscript finalization.

---

## Dataset Attribution

### Internal Dataset

Rashid, Mohammad Riadur; Sharmin, Shayla;
Khatun, Tania; Hasan, Md Zahid;
Uddin, Mohammad Shorif (2024).

Eye Disease Image Dataset.
Mendeley Data, Version 1.

DOI: 10.17632/s9bfhswzjb.1

https://data.mendeley.com/datasets/s9bfhswzjb/1

### External Dataset

ODIR-5K: Ocular Disease Intelligent Recognition.

Used for external research evaluation.

Original dataset files are not redistributed through
this repository.

---

## Project Status

- Dataset preparation: Completed
- Comparative model training: Completed
- Internal evaluation: Completed
- External evaluation: Completed
- Grad-CAM research: Completed
- Full-stack application: Implemented and tested
- Private model hosting: Completed
- Fresh Windows dependency validation: Completed
- Online deployment: Pending
- Research manuscript finalization: Pending

---

## License and Distribution

This project is currently maintained for authorized
academic and research use.

A final source-code distribution license has not yet
been selected.

Private model hosting has been authorized by the
project team. Public redistribution clearance remains
pending.

Third-party datasets, libraries, and pretrained models
remain subject to their respective license terms.

---

## Disclaimer

RetinaAI is an experimental academic research platform.

The project is not a medical device and has not been
clinically validated for diagnostic use.

The application outputs, probabilities, explanations,
and PDF reports must not be used as a substitute for
professional medical assessment.

---

<p align="center">
    RetinaAI | Explainable AI for Retinal Image Research
</p>
