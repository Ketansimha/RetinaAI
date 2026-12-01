
# RetinaAI Installation Guide

## 1. System Requirements

Verified development and validation environment:

| Component | Configuration |
|---|---|
| Operating system | Windows 64-bit |
| Python | 3.13.7 |
| PyTorch | 2.15.0+cpu |
| TorchVision | 0.29.2+cpu |
| Inference device | CPU |
| Development editor | Visual Studio Code |
| Tested system memory | 8 GB RAM |

The application supports CPU inference without
requiring a dedicated GPU.

GPU training requires a separately configured
environment.

At least 8 GiB of free disk space is recommended
for initial installation and validation.

## 2. Required Project Resources

The source repository contains:

- Application source code.
- Machine learning implementation.
- Model configurations.
- Trusted model manifest.
- Aggregate research results.
- Dependency configurations.
- Verification tests.
- Documentation.

The repository does not distribute:

- Original retinal datasets.
- Trained model weight files.
- Private verification tensors.
- Runtime databases.
- Saved user images.
- Private research backups.
- Access credentials.

Model artifacts must be supplied separately
or retrieved through authorized private
Hugging Face access.

## 3. Create the Python Environment

Run the following commands from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Verify Python:

```powershell
python --version
```

Prepare pip:

```powershell
python -m pip install --upgrade pip==26.3 --index-url https://pypi.org/simple
```

## 4. Install CPU PyTorch

Install the verified CPU-specific builds using
the official PyTorch CPU package index.

```powershell
python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
```

Verify:

```powershell
python -c "import torch, torchvision; print(torch.__version__); print(torchvision.__version__); print(torch.cuda.is_available())"
```

Expected:

    2.15.0+cpu
    0.29.2+cpu
    False

## 5. Install Core Application Dependencies

```powershell
python -m pip install -r requirements.txt --index-url https://pypi.org/simple --timeout 60 --retries 5
```

Verify dependency consistency:

```powershell
python -m pip check
```

Expected:

    No broken requirements found.

The application uses opencv-python-headless.

Installing multiple OpenCV distributions into
the same environment should be avoided.

## 6. Optional Dependency Groups

### Research Dependencies

```powershell
python -m pip install -r requirements-research.txt
```

Required for dataset preparation, augmentation,
research analysis and training workflows.

### Development Dependencies

```powershell
python -m pip install -r requirements-dev.txt
```

Required for application integration tests and
dependency vulnerability auditing.

### Streamlit Dependencies

```powershell
python -m pip install -r requirements-streamlit.txt
```

The optional Streamlit interface may depend on
local research artifacts not distributed in
the source repository.

## 7. Model Loading Configuration

### 7.1 Local-Only Mode

Local model loading is the default configuration.

Set:

```powershell
$env:RETINAAI_ALLOW_REMOTE="0"
```

Provide verified model artifacts under:

    models/inference/

Each experiment requires:

    model.safetensors
    model_config.json
    export_verification.json

The model files must match the trusted
manifest recorded in:

    configs/hf_model_manifest.json

Reference equivalence tests additionally
require original verification_outputs.npz files.

### 7.2 Hybrid Mode

Hybrid loading supports local model priority
and authorized Hugging Face retrieval.

Authenticate using the Hugging Face CLI:

```powershell
hf auth login
```

Use a read-only token with the required
repository permissions.

Enable remote model retrieval:

```powershell
$env:RETINAAI_ALLOW_REMOTE="1"
```

The private model repository is:

    Ketansimha/RetinaAI-Models

Verified model revision:

    01c0f49a9e60e8a975f5795cf1f05f7a1b7691d2

The application checks model integrity
against the trusted local manifest.

Authorized remote retrieval requires
Hugging Face connectivity.

Never add access tokens to source files,
documentation, or Git commits.

## 8. Environment Variables

| Variable | Default |
|---|---|
| RETINAAI_ALLOW_REMOTE | 0 |
| RETINAAI_MODEL_ROOT | models/inference |
| RETINAAI_HF_REVISION | Verified model revision |
| RETINAAI_ENV | development |
| RETINAAI_ORIGIN | http://127.0.0.1:8000 |
| RETINAAI_SECURE_COOKIE | 0 in development |
| HF_TOKEN | Not configured |

Production mode requires additional configuration
and secure session settings.

## 9. Verify the Model Service

```powershell
python -m webapp.core.model_service
```

When all seven model artifacts are available,
the expected result includes:

    Available models: 7
    Device: CPU
    Shared model manager: Enabled
    MODEL SERVICE VERIFIED!

## 10. Start the Application

```powershell
python -m uvicorn webapp.main:app --host 127.0.0.1 --port 8000
```

Open:

    http://127.0.0.1:8000

The application provides registration,
authentication, image analysis, Grad-CAM,
PDF reports, optional analysis history,
and research analytics.

Stop the server using Ctrl+C.

## 11. Verification Tests

### Local Reference Inference

```powershell
python -m tests.test_hybrid_registry
```

This test requires original local verification
tensors and model artifacts.

### Application Regression

```powershell
python -m webapp.tests.run_regression
```

Requires the development dependency group
and the local resources used by the tests.

### Research Pipeline

```powershell
python -m tests.test_preprocessing
python -m tests.test_augmentation
python -m tests.test_data_pipeline
```

These tests require the corresponding locally
prepared datasets.

## 12. Troubleshooting

### CPU PyTorch Package Not Found

Install the CPU-specific PyTorch versions
from the official CPU package index before
installing requirements.txt.

### Package Download Timeout

Retry the failed command using the official
package index and increased timeout.

Do not disable TLS certificate verification.

### pwdlib Installation Failure

Confirm package availability:

```powershell
python -m pip index versions pwdlib --index-url https://pypi.org/simple
```

The verified authentication version is 0.4.2.

If necessary, install the verified package
and Argon2 dependencies before retrying the
main requirements installation.

### No Models Available

Check that:

- Required local model artifacts exist.
- The configured model directory is correct.
- Model files match the trusted manifest.
- Remote loading is enabled when required.
- Authorized Hugging Face access is available.

### Model Integrity Failure

Do not bypass artifact integrity verification.

Restore the verified model files or retrieve
the authorized pinned revision again.

### Hugging Face Connection Failure

Verify network connectivity and authentication.

When all verified local models are available,
local-only mode can be used without remote
model discovery.

## 13. Verified Installation Scope

A newly created Windows virtual environment
successfully demonstrated:

- CPU PyTorch installation.
- Installation of all four dependency groups.
- Verification of 39 explicitly pinned packages.
- Headless OpenCV compatibility.
- Argon2id authentication.
- Seven-model reference inference equivalence.
- Nine-class preprocessing and augmentation.
- Dataset pipeline compatibility.
- Ten successful application regression suites.
- 135 reported checks in passed regression suites.
- Streamlit and Plotly import compatibility.

Fresh Linux deployment, standalone Streamlit
execution, and complete fresh-clone operation
remain to be verified.

## 14. Production Deployment

The local development commands in this guide
are not a complete production deployment recipe.

Production deployment additionally requires:

- HTTPS.
- Secure session cookies.
- Restricted application origin.
- Protected credentials.
- Persistent storage configuration.
- Appropriate resource limits.
- Privacy and retention controls.
- Deployment-specific security testing.

## 15. Research Use Only

RetinaAI is not intended for clinical diagnosis.

Only suitable non-identifiable research images
should be used with the application.
