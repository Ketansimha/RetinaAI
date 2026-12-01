
# RetinaAI System Architecture

## 1. Introduction

RetinaAI is a full-stack explainable deep learning
research platform for nine-class retinal image
classification.

The architecture separates machine learning inference,
application services, research analytics, authentication,
model hosting, and frontend presentation.

The system is designed for CPU-compatible inference
and memory-efficient execution.

## 2. Architecture Objectives

- Support seven trained deep learning models.
- Preserve original trained model parameters.
- Enable local and authorized remote model loading.
- Verify model artifact integrity.
- Provide explainable predictions.
- Present reproducible research results.
- Separate application logic from frontend presentation.
- Protect user sessions and optional analysis history.
- Minimize memory usage during model switching.

## 3. High-Level System Architecture

```mermaid
flowchart TD
    U[Research User] --> UI[Web Interface]

    UI --> API[FastAPI Application]

    API --> MW[Security and Request Middleware]

    MW --> AUTH[Authentication API]
    MW --> PRED[Prediction API]
    MW --> CAM[Explainability API]
    MW --> REP[PDF Report API]
    MW --> HIS[Analysis History API]
    MW --> RES[Research Analytics API]

    AUTH --> AS[Authentication Service]
    AS --> DB[(SQLite Database)]

    HIS --> HS[History Service]
    HS --> DB

    PRED --> INF[Inference Engine]
    CAM --> EXP[Explainability Engine]

    REP --> RS[Report Service]
    RS --> INF
    RS --> EXP

    RES --> RDS[Research Data Service]
    RDS --> JSON[Aggregate Research JSON]

    INF --> MM[Shared Model Manager]
    EXP --> MM

    MM --> REG[Hybrid Model Registry]

    REG --> LOCAL[Local Model Artifacts]
    REG --> HF[Private Hugging Face Hub]

    HF --> CACHE[Verified Model Cache]

    LOCAL --> VERIFY[SHA-256 Verification]
    CACHE --> VERIFY

    VERIFY --> TORCH[PyTorch CPU Inference]
```

## 4. Architecture Layers

### 4.1 Presentation Layer

The frontend is implemented using HTML, CSS and
JavaScript.

Primary interfaces include:

- Landing page.
- User registration.
- User login.
- Application dashboard.
- Retinal image analysis.
- Grad-CAM visualization.
- Analysis history.
- Research analytics.

The frontend communicates with the backend using
HTTP API requests.

### 4.2 Application Layer

FastAPI provides the application entry point,
routing, request validation and service integration.

Application modules include:

| Module | Responsibility |
|---|---|
| Authentication API | Registration, login and logout |
| Prediction API | Retinal image classification |
| Explainability API | Grad-CAM generation |
| Report API | PDF report generation |
| History API | Optional saved analyses |
| Research API | Aggregate research analytics |

### 4.3 Service Layer

The service layer separates application operations
from API routing.

Core services include:

- Authentication service.
- Model service.
- Research data service.
- Report service.
- History service.
- Image validation utilities.
- Rate-limiting service.
- Security middleware.

### 4.4 Machine Learning Layer

The machine learning layer contains:

- Retinal image preprocessing.
- Model architecture construction.
- Model discovery and loading.
- Prediction inference.
- Grad-CAM explanation generation.
- Artifact integrity verification.

The inference and explainability engines share a
single model manager.

### 4.5 Data Storage Layer

SQLite is used for:

- User account information.
- Password hashes.
- Server-side session records.
- Optional saved analysis metadata.
- Explicitly saved image bytes.

Aggregate research results are stored separately in
a portable JSON file.

The application does not require the original training
dataset for standard prediction functionality.

## 5. Model Architecture Support

| Model | Input Resolution | Output Classes |
|---|---:|---:|
| Custom CNN | 224 x 224 | 9 |
| MobileNetV2 | 224 x 224 | 9 |
| InceptionV3 | 299 x 299 | 9 |
| ResNet50 | 224 x 224 | 9 |
| Vision Transformer | 224 x 224 | 9 |
| Standard Swin-Tiny | 224 x 224 | 9 |
| Regularized Swin-Tiny | 224 x 224 | 9 |

All model parameters are loaded from verified
FP32 Safetensors artifacts.

Inference runs in evaluation mode without updating
trained model parameters.

## 6. Prediction Workflow

```mermaid
flowchart TD
    A[Authenticated User] --> B[Upload Research Image]
    B --> C[Validate Request and Image]
    C --> D[Select Model]
    D --> E[Retinal Image Preprocessing]
    E --> F[Construct Input Tensor]
    F --> G[Load Verified Model]
    G --> H[CPU Forward Pass]
    H --> I[Output Logits]
    I --> J[Softmax Transformation]
    J --> K[Nine-Class Model Scores]
    K --> L[Predicted Class]
    K --> M[Probability Visualization]
    L --> N[Optional Analysis History]
    M --> O[Research Result Display]
```

The output scores are experimental classification
probabilities and are not calibrated clinical risk
estimates.

## 7. Hybrid Model Loading Architecture

RetinaAI supports two model-loading configurations:

### Local-Only Mode

The default configuration loads model artifacts
from the local inference directory.

No Hugging Face connectivity is required when
all necessary local artifacts are present.

### Hybrid Mode

Hybrid mode prioritizes verified local model
artifacts and enables remote retrieval when
local artifacts are unavailable.

```mermaid
flowchart TD
    A[Model Request] --> B{Model Already Loaded?}

    B -->|Yes| C[Reuse Active Model]
    B -->|No| D{Local Artifacts Available?}

    D -->|Yes| E[Select Local Artifacts]
    D -->|No| F{Remote Loading Enabled?}

    F -->|No| G[Reject Unavailable Model]
    F -->|Yes| H[Retrieve Pinned HF Artifacts]

    H --> I[Local Download Cache]

    E --> J[Verify SHA-256]
    I --> J

    J --> K{Integrity Valid?}
    K -->|No| L[Reject Model]
    K -->|Yes| M[Release Previous Model]

    M --> N[Construct Architecture]
    N --> O[Load State Dictionary Strictly]
    O --> P[CPU Evaluation Mode]
    P --> Q[Execute Inference]
```

The diagram describes the logical model-loading
workflow rather than exact function call order.

The trusted local manifest is used to validate
model artifacts.

Remote-enabled model discovery currently requires
Hugging Face connectivity, even when local model
artifacts are present.

## 8. Model Artifact Structure

Each inference model includes:

```text
models/inference/<experiment>/
    model.safetensors
    model_config.json
    export_verification.json
```

Local numerical verification additionally requires
the original reference tensor file:

```text
verification_outputs.npz
```

Reference tensors are not included in the hosted
model repository or GitHub distribution.

## 9. Explainability Architecture

Grad-CAM is supported for the two Swin models.

```mermaid
flowchart TD
    A[Research Image] --> B[Image Preprocessing]
    B --> C[Verified Swin Model]
    C --> D[Target Class Selection]

    C --> E[Target Layer Activations]
    D --> F[Target Logit Gradients]

    E --> G[Grad-CAM Computation]
    F --> G

    G --> H[Native Activation Map]
    H --> I[Resize Heatmap]
    I --> J[Apply Color Mapping]
    J --> K[Blend with Processed Image]
    K --> L[Visual Explanation]
```

Target layer:

```text
layers.3.blocks.1.norm1
```

Native activation map resolution: 7 x 7.

The explanation indicates model-associated spatial
activation. It is not a clinically validated
segmentation or lesion localization result.

## 10. Authentication and Privacy

```mermaid
flowchart TD
    A[Registration] --> B[Validate Credentials]
    B --> C[Argon2id Password Hash]
    C --> D[(User Database)]

    E[Login] --> F[Rate Limit and Validation]
    F --> G[Verify Password Hash]
    D --> G

    G --> H[Generate Session Token]
    H --> I[Store Hashed Session Token]
    H --> J[HttpOnly Session Cookie]

    J --> K[Protected API Request]
    K --> L[Validate Session]

    L --> M{Session Valid?}
    M -->|Yes| N[Allow Protected Operation]
    M -->|No| O[Reject Request]
```

Session records support expiration and revocation.

Analysis history is disabled by default for each
prediction unless the user explicitly selects
the saving option.

Saved analyses are associated with the authenticated
account.

## 11. Research Analytics Architecture

Research analytics are served from:

```text
webapp/data/research_results.json
```

The portable research data contains aggregate results
rather than individual retinal images or individual
prediction records.

Available analytics include:

- Internal and external model evaluation.
- Classification metrics.
- Confusion matrices.
- ROC curves.
- Training histories.
- Statistical comparisons.
- Grad-CAM evaluation.
- Application inference benchmarks.

The analytics service reports previously generated
research results. It does not retrain models or
recalculate scientific results from incoming user
images.

## 12. Resource Management

The application uses:

- CPU-compatible inference.
- A shared model manager.
- Single active model management.
- Model reuse.
- Explicit model unloading.
- Request body size limits.
- Bounded concurrent request reception.
- Request reception timeouts.
- Temporary request storage and cleanup.

The tested development configuration uses four
PyTorch CPU threads.

Multiple independent server workers may duplicate
model memory and process-local rate limiter state.

## 13. Implementation Mapping

| Component | Source Location |
|---|---|
| Application entry point | webapp/main.py |
| Configuration | webapp/core/config.py |
| Database | webapp/core/database.py |
| Authentication | webapp/core/auth_service.py |
| Request middleware | webapp/core/middleware.py |
| Model service | webapp/core/model_service.py |
| Model registry | src/model_registry.py |
| Model factory | src/model.py |
| Hugging Face store | src/hf_model_store.py |
| Preprocessing | src/preprocessing.py |
| Inference engine | src/inference.py |
| Explainability engine | src/explainability.py |
| Report service | webapp/core/report_service.py |
| History service | webapp/core/history_service.py |
| Research service | webapp/core/research_service.py |
| Frontend pages | webapp/frontend/ |
| Frontend assets | webapp/static/ |
| Regression tests | webapp/tests/ |

## 14. Architecture Verification

The implementation has demonstrated:

- Seven-model local inference.
- Seven-model remote-origin inference.
- Exact reference logit equivalence for all seven
  models in the tested environments.
- Successful local and hybrid model discovery.
- Successful remote-mode application API testing.
- Ten successful application regression suites.
- 135 reported checks in passed regression suites.
- Successful fresh Windows dependency installation.

Remote-mode application testing used previously
verified Hugging Face cache files.

## 15. Deployment Status and Limitations

The local research application is implemented
and tested.

The following remain outstanding:

- Fresh Linux deployment verification.
- End-to-end deployment with an initially empty
  Hugging Face cache.
- Production HTTPS and reverse proxy configuration.
- Production secret management.
- Additional security hardening.
- Encrypted image storage and retention controls.
- Deployment load testing.
- Clinical validation.

RetinaAI is intended exclusively for academic and
research use.
