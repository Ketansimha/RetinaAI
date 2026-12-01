
# RetinaAI API Reference

## 1. Overview

RetinaAI provides a FastAPI backend for experimental
retinal image classification, Grad-CAM explainability,
research analytics, authentication, PDF generation,
and optional analysis history.

Default development base URL:

    http://127.0.0.1:8000

The API is intended for academic research use only.

## 2. Authentication

The application uses server-side session authentication.

Passwords are hashed using Argon2id.

After successful authentication, the server issues
an HttpOnly session cookie.

Session records support expiration and revocation.

Protected endpoints require a valid authenticated
session.

State-changing requests are subject to application
origin validation.

## 3. Authentication Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | /api/auth/register | Register a user |
| POST | /api/auth/login | Authenticate a user |
| GET | /api/auth/me | Retrieve session information |
| POST | /api/auth/logout | Revoke the current session |

Registration requires valid account information
and a password satisfying the configured policy.

Duplicate accounts and invalid credentials
are rejected.

Authentication endpoints are protected by
rate-limiting controls.

## 4. Model Discovery

### GET /api/models

Returns the available verified model experiments.

Model information includes:

- Experiment identifier.
- Display name.
- Architecture.
- Number of classification categories.
- Input image size.
- Best training epoch.
- Parameter count.
- Model artifact size.
- Model source.
- Grad-CAM support.

The response also includes the default model,
inference device, and model-loading configuration.

### Supported Experiment Identifiers

| Experiment Identifier | Model |
|---|---|
| EXP01_custom_cnn_baseline | Custom CNN |
| EXP02_mobilenetv2_baseline | MobileNetV2 |
| EXP03_inceptionv3_baseline | InceptionV3 |
| EXP04_resnet50_baseline | ResNet50 |
| EXP05_vit_baseline | Vision Transformer |
| EXP06_swin_tiny_baseline | Standard Swin |
| EXP07_swin_tiny_improved | Regularized Swin |

Model availability depends on verified local
artifacts and remote-loading configuration.

## 5. Prediction API

### POST /api/predict

Performs experimental nine-class classification
on an uploaded retinal image.

Content type:

    multipart/form-data

### Request Parameters

| Parameter | Type | Description |
|---|---|---|
| file | Image file | Input research image |
| experiment | String | Model experiment identifier |
| save_history | Boolean | Explicitly save the analysis |

The default value of save_history is false.

### Response Information

The prediction response includes:

- Experiment identifier.
- Model display name.
- Model architecture.
- Best training epoch.
- Predicted class label.
- Predicted class name.
- Highest model probability.
- Probabilities for all nine classes.
- Preprocessed image representation.
- Model input size.
- Preprocessing time.
- Model loading time.
- Inference time.
- Total processing time.
- Inference device.
- Optional history information.
- Research-use disclaimer flags.

The returned model probabilities are not
calibrated clinical risk estimates.

## 6. Explainability API

### POST /api/gradcam

Generates a Grad-CAM visual explanation.

Content type:

    multipart/form-data

### Supported Models

- EXP06_swin_tiny_baseline
- EXP07_swin_tiny_improved

### Request Parameters

| Parameter | Type | Description |
|---|---|---|
| file | Image file | Input research image |
| experiment | String | Supported Swin experiment |
| target_class | Optional integer | Target class label from 0 to 8 |
| alpha | Float | Overlay opacity from 0 to 1 |

When no target class is provided, the predicted
class is used as the explanation target.

Default overlay opacity: 0.4.

### Response Information

The response includes:

- Model and experiment information.
- Predicted class.
- Explanation target class.
- Predicted and target probabilities.
- Target model layer.
- Processed input image.
- Colored heatmap.
- Blended image overlay.
- Native heatmap dimensions.
- Output heatmap dimensions.
- Degenerate heatmap indicator.
- Processing and explanation timings.
- Research-use disclaimer flags.

Target layer:

    layers.3.blocks.1.norm1

The native Grad-CAM resolution is 7 x 7.

Grad-CAM visualizations are not clinically
validated lesion localization results.

## 7. PDF Report API

### POST /api/reports/generate

Generates a downloadable research report.

The server performs classification and, when
requested for a supported model, Grad-CAM generation.

The report may include:

- Research image information.
- Selected model information.
- Predicted classification.
- Class probabilities.
- Grad-CAM visualization.
- Historical research evaluation metrics.
- Research-use disclaimer.
- Unique report identifier.

Successful responses contain PDF data.

The response includes a report identifier
through the X-Report-ID header.

Reports are research artifacts, not clinical
diagnostic reports.


### Request Parameters

Content type: multipart/form-data

| Parameter | Type | Default | Description |
|---|---|---|---|
| file | Image file | Required | Input research image |
| experiment | String | DEFAULT_MODEL | Model experiment identifier |
| include_gradcam | Boolean | false | Include Grad-CAM explanation |
| target_class | Optional integer | None | Explanation target from 0 to 8 |
| alpha | Float | 0.40 | Heatmap opacity from 0 to 1 |

A valid authenticated session and permitted request
origin are required.

Grad-CAM report generation is supported only for
Standard Swin and Regularized Swin.

The maximum uploaded image size is 20 MiB.

### Response

Content type: application/pdf

Response headers:

- Content-Disposition: attachment with generated filename.
- Cache-Control: no-store.
- X-Content-Type-Options: nosniff.
- X-Report-ID: unique research report identifier.

The endpoint returns HTTP 503 when the shared
prediction resource is busy.


## 8. Analysis History API

### GET /api/history

Retrieves saved analyses belonging to the
authenticated user.

### GET /api/history/{id}/image

Returns the saved image associated with
an authorized analysis record.

### DELETE /api/history/{id}

Deletes an analysis record owned by the
authenticated user.

Cross-account access is rejected.

Analysis history is optional and is not
enabled automatically for each prediction.

The current application limits saved analyses
to ten records per account, subject to a
50 MiB per-account image-storage limit.

Deletion does not guarantee secure physical
erasure from storage.

## 9. Research Analytics API

Research endpoints expose previously generated
aggregate scientific results.

They do not retrain models or recompute research
metrics using newly uploaded images.

| Method | Endpoint |
|---|---|
| GET | /api/research/overview |
| GET | /api/research/comparison |
| GET | /api/research/statistics |
| GET | /api/research/explainability |
| GET | /api/research/benchmark |
| GET | /api/research/classwise |
| GET | /api/research/training/{experiment} |
| GET | /api/research/confusion/{experiment} |
| GET | /api/research/roc/{experiment} |

### Confusion Matrix Cohort

The confusion matrix endpoint supports:

    cohort=internal

or:

    cohort=external

The external evaluation has different reference
category coverage from the internal evaluation.

The API returns aggregate metrics and does not
expose individual prediction records.

## 10. Request Limits

| Configuration | Limit |
|---|---|
| Maximum uploaded image size | 20 MiB |
| Maximum multipart request size | 21 MiB |
| Maximum authentication request size | 16 KiB |
| Request reception timeout | 60 seconds |
| Concurrent protected request-body reception | 2 |

Requests exceeding the configured limits
are rejected.

Image content is validated before inference.

## 11. Error Handling

| HTTP Status | General Meaning |
|---:|---|
| 200 | Successful operation |
| 201 | Resource created |
| 400 | Invalid request |
| 401 | Authentication required or invalid session |
| 403 | Forbidden operation or invalid origin |
| 404 | Requested resource unavailable |
| 408 | Request reception timeout |
| 409 | Resource conflict |
| 413 | Request or upload too large |
| 422 | Request validation failure |
| 429 | Rate limit exceeded |
| 500 | Internal server or processing error |
| 503 | Temporary service or resource limitation |

The precise response status and error payload
depend on the relevant endpoint implementation.

## 12. Interactive API Schema

FastAPI generates an OpenAPI schema from the
implemented routes and request models.

When enabled by the application configuration,
the standard documentation routes are:

    /docs
    /redoc
    /openapi.json

The implemented OpenAPI schema and source code
are authoritative for exact API fields.

## 13. Security Considerations

- Authenticate before accessing protected endpoints.
- Do not expose Hugging Face access credentials.
- Do not upload identifiable patient images.
- Use HTTPS for production deployment.
- Configure secure session cookies.
- Configure the permitted application origin.
- Avoid exposing private application storage.
- Use authorized model repository credentials only.

The development API has undergone integration,
authentication, privacy, upload and resource
management testing.

Production security validation remains outstanding.


## Additional Application Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/models/classes | Retrieve classification category mapping |
| GET | /api/info | Retrieve application information |
| GET | /api/health | Application health verification |

The endpoint implementation determines the exact
response structure and authentication requirements.


## 14. Disclaimer

RetinaAI APIs are intended for academic research.

The application is not a clinically validated
diagnostic system.
