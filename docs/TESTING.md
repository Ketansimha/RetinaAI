
# RetinaAI Testing and Validation

## 1. Overview

RetinaAI follows a multi-stage verification strategy
covering dataset preparation, model inference,
artifact integrity, application integration,
authentication, privacy and resource management.

Software verification is distinguished from scientific
model evaluation and clinical validation.

Passing software tests does not establish medical
diagnostic reliability.

## 2. Testing Strategy

```mermaid
flowchart TD
    A[Verification Strategy] --> B[Dataset Pipeline]
    A --> C[Model Verification]
    A --> D[Application Integration]
    A --> E[Security Testing]
    A --> F[Environment Validation]

    B --> B1[Preprocessing]
    B --> B2[Augmentation]
    B --> B3[Data Pipeline]

    C --> C1[Reference Inference]
    C --> C2[Artifact SHA-256]
    C --> C3[Remote Model Retrieval]

    D --> D1[Prediction API]
    D --> D2[Grad-CAM API]
    D --> D3[PDF Reports]
    D --> D4[Research Analytics]
    D --> D5[Analysis History]

    E --> E1[Authentication]
    E --> E2[Session Privacy]
    E --> E3[Upload Protection]
    E --> E4[Resource Management]

    F --> F1[Dependency Installation]
    F --> F2[CPU Compatibility]
    F --> F3[Regression Testing]
```

## 3. Testing Environment

| Component | Verified Configuration |
|---|---|
| Operating system | Windows 64-bit |
| Python | 3.13.7 |
| PyTorch | 2.15.0+cpu |
| TorchVision | 0.29.2+cpu |
| Inference device | CPU |
| System memory | 8 GB |
| Validation OpenCV | opencv-python-headless |
| Test execution | Python modules and assertions |

The application was verified using the original
development environment and a newly installed
isolated Windows virtual environment.

## 4. Test Prerequisites

Install the CPU PyTorch packages before installing
the development requirements.

See INSTALLATION.md for environment setup.

```powershell
python -m pip install -r requirements-dev.txt
python -m pip check
```

Some tests require separately supplied local resources:

- Prepared retinal datasets.
- Dataset split metadata.
- Verified model artifacts.
- Original reference verification tensors.
- Local research evaluation artifacts.
- Authorized Hugging Face credentials.

These resources are not distributed through GitHub.

## 5. Dataset Pipeline Verification

### 5.1 Preprocessing Test

```powershell
python -m tests.test_preprocessing
```

Verification includes:

- Valid image decoding.
- Retinal region cropping.
- Image resizing.
- Expected output dimensions.
- Coverage of all nine categories.

Latest verified result:

| Metric | Result |
|---|---|
| Categories tested | 9 |
| Categories passed | 9 |
| Output dimensions | 224 x 224 x 3 |
| Status | Passed |

### 5.2 Augmentation Test

```powershell
python -m tests.test_augmentation
```

Verification includes image transformation
compatibility and output tensor checks.

| Metric | Result |
|---|---|
| Categories tested | 9 |
| Categories passed | 9 |
| Augmented samples generated | 36 |
| Tensor checks | Passed |

### 5.3 Data Pipeline Test

```powershell
python -m tests.test_data_pipeline
```

Verification includes:

- Dataset split consistency.
- Image tensor dimensions.
- Label tensor dimensions.
- Tensor data types.
- Validation determinism.
- Class weight consistency.

| Metric | Result |
|---|---|
| Training images | 3,058 |
| Validation images | 649 |
| Testing images | 655 |
| Test batch size | 8 |
| Validation determinism | Passed |
| Class weight verification | Passed |

The tests may regenerate local image visualization
artifacts, which must remain outside source control.

## 6. Model Service Verification

```powershell
python -m webapp.core.model_service
```

Expected results when all model artifacts are available:

- Seven available models.
- Nine classification categories.
- Two Grad-CAM-supported models.
- CPU inference.
- Shared model manager.

## 7. Local Reference Inference Verification

```powershell
python -m tests.test_hybrid_registry
```

The test loads each verified local inference model
and compares its generated logits against the
original exported reference logits.

Verification includes:

- Model construction.
- Strict state dictionary loading.
- Evaluation mode.
- Reference forward pass.
- Numerical equivalence.
- Predicted class agreement.
- Active model reuse.
- Model unloading.

| Model | Maximum Logit Difference | Status |
|---|---:|---|
| Custom CNN | 0.0 | Passed |
| MobileNetV2 | 0.0 | Passed |
| InceptionV3 | 0.0 | Passed |
| ResNet50 | 0.0 | Passed |
| Vision Transformer | 0.0 | Passed |
| Standard Swin | 0.0 | Passed |
| Regularized Swin | 0.0 | Passed |

All seven models reproduced the stored reference
logits exactly in the tested CPU environments.

These results establish numerical equivalence for
the tested reference tensors, not all possible inputs.

## 8. Hugging Face Model Store Verification

The private model repository contains seven
trained inference checkpoints.

The model store test verifies:

- Pinned repository revision.
- Trusted model manifest.
- Classification mapping.
- Remote artifact retrieval.
- SHA-256 integrity.
- Remote-disabled behavior.
- Unknown experiment rejection.

```powershell
python -m tests.test_hf_model_store
```

Authorized access to the private model repository
is required.

## 9. Remote-Origin Inference Verification

```powershell
python -m tests.test_remote_registry
```

The remote registry test verifies:

- Local model priority.
- Remote-only model discovery.
- Remote artifact loading.
- Reference logit equivalence.
- Prediction agreement.
- Model reuse and unloading.
- Remote-disabled protection.

A temporary empty local model directory is used
to simulate the absence of local inference weights.

| Verification | Result |
|---|---|
| Models privately hosted | 7 |
| Model artifacts verified | 21/21 |
| Total staged files hash-verified | 25/25 |
| Remote-origin models passed | 7/7 |
| Exact reference logit matches | 7/7 |
| Maximum reference logit difference | 0.0 |

Remote inference verification used previously
downloaded and integrity-verified cache files.

Fresh deployment with an initially empty cache
remains to be tested end to end.

## 10. Full-Stack Regression Pipeline

Execute the complete regression pipeline:

```powershell
$env:RETINAAI_ALLOW_REMOTE="0"

Remove-Item Env:RETINAAI_MODEL_ROOT -ErrorAction SilentlyContinue

Remove-Item Env:RETINAAI_HF_REVISION -ErrorAction SilentlyContinue

python -m webapp.tests.run_regression
```

The regression runner executes ten integration
test suites using separate Python subprocesses.

## 11. Regression Test Coverage

| Test Suite | Test Module | Reported Checks |
|---|---|---:|
| Analysis History | test_history.py | 13 |
| Authentication | test_auth.py | 12 |
| Prediction API | test_prediction.py | 14 |
| Grad-CAM API | test_explainability.py | 13 |
| Research Analytics API | test_research.py | 19 |
| PDF Report API | test_reports.py | 19 |
| Authentication Security | test_rate_limiter.py | 12 |
| Upload Security | test_upload_security.py | 14 |
| Privacy and Session Security | test_privacy.py | 12 |
| Resource Management | test_resource_management.py | 7 |
| Total | 10 suites | 135 |

The reported check counts are predefined by
the regression runner.

They are not a dynamically measured source-code
coverage percentage.

## 12. Latest Regression Results

The latest verified fresh Windows validation
was completed on 1 December 2026.

| Test Suite | Status | Execution Time |
|---|---|---:|
| Analysis History | Passed | 8.38 s |
| Authentication | Passed | 7.03 s |
| Prediction API | Passed | 16.52 s |
| Grad-CAM API | Passed | 23.03 s |
| Research Analytics API | Passed | 8.82 s |
| PDF Report API | Passed | 21.77 s |
| Authentication Security | Passed | 9.16 s |
| Upload Security | Passed | 6.72 s |
| Privacy and Session Security | Passed | 7.56 s |
| Resource Management | Passed | 6.61 s |

Overall result:

- Passed suites: 10/10.
- Failed suites: 0.
- Reported checks in passed suites: 135/135.
- Total execution time: 115.62 seconds.
- Retraining performed: No.

Execution times are environment-dependent and
are not deployment performance guarantees.

## 13. Regression History

| Validation Stage | Suites Passed | Reported Checks |
|---|---:|---:|
| Phase 11 application integration | 10/10 | 135/135 |
| Phase 12 hybrid integration | 10/10 | 135/135 |
| Phase 13 fresh Windows environment | 10/10 | 135/135 |

All three regression runs passed.

## 14. Application Functionality Coverage

The prediction API tests cover all seven models.

The explainability API tests cover both Swin models,
including default and alternate target classes.

The PDF report tests cover:

- Seven classification reports.
- Two Grad-CAM-enhanced reports.
- Unique report identifiers.
- Authentication and request validation.

Research API tests verify aggregate metrics and
the consistency of original research results.

## 15. Authentication and Privacy Testing

Verification includes:

- Unauthenticated access rejection.
- Duplicate registration rejection.
- Invalid password rejection.
- Session creation and revocation.
- Expired session rejection.
- Session rotation.
- Cookie attributes.
- Cross-origin request rejection.
- Account-specific history access.
- Private file access rejection.
- Protected response cache controls.

Application integration tests use isolated
temporary databases where implemented.

The existing application database is not intended
to be modified by these tests.

## 16. Upload and Resource Testing

Verification includes:

- Oversized request rejection.
- Invalid Content-Length rejection.
- Duplicate Content-Length rejection.
- Request length mismatch rejection.
- Streamed request limits.
- Request reception timeout.
- Concurrent request saturation.
- Resource recovery.
- Temporary storage cleanup.
- Client disconnection cleanup.

These checks validate selected resource management
behaviors under the tested conditions.

## 17. Fresh Environment Validation

A separate Windows virtual environment was used
to validate dependency installation.

Results:

| Verification | Status |
|---|---|
| CPU PyTorch installation | Passed |
| Production dependency installation | Passed |
| Explicit package version checks | 39/39 |
| Dependency consistency | Passed |
| Headless OpenCV compatibility | Passed |
| Argon2id password hashing | Passed |
| Core application imports | Passed |
| FastAPI application imports | Passed |
| Seven-model reference inference | Passed |
| Research data pipeline | Passed |
| Full-stack regression | Passed |
| Streamlit and Plotly imports | Passed |

The full regression ran after installing the
development and research dependency groups.

Streamlit dependencies were subsequently installed
and checked for import compatibility.

Standalone Streamlit application execution in the
fresh environment has not been fully verified.

## 18. Dependency Vulnerability Auditing

With development requirements installed:

```powershell
python -m pip_audit
```

Known-vulnerability auditing complements application
testing but does not establish complete security.

Specialized CPU binary distributions may require
separate verification if unsupported by the
vulnerability data provider.

## 19. Test Evidence Preservation

Regression logs and JSON summaries are stored
in local backup directories.

These may contain machine-specific paths and
other local implementation information.

The source repository excludes private logs,
reference tensors, test-generated medical image
visualizations and runtime databases.

Aggregate test outcomes are documented separately.

## 20. Outstanding Verification

Additional testing is required for:

- Fresh-clone application execution.
- Linux deployment compatibility.
- Cold-cache remote model retrieval.
- Production HTTPS configuration.
- Reverse proxy configuration.
- Persistent storage protection.
- History quota boundary conditions.
- Browser compatibility.
- Standalone Streamlit execution.
- Production resource and concurrency testing.
- Independent security review.
- Clinical validation.

## 21. Conclusion

RetinaAI has passed its defined local research
and application integration verification stages.

The results establish reproducibility of the tested
software and model reference outputs.

They do not establish clinical validity, production
security certification or reliable performance across
unseen medical populations.
