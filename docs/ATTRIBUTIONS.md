
# RetinaAI — Third-Party Attributions

## 1. Internal Dataset

Dataset: Eye Disease Image Dataset

Contributors:
- Mohammad Riadur Rashid
- Shayla Sharmin
- Tania Khatun
- Md Zahid Hasan
- Mohammad Shorif Uddin

Publisher: Mendeley Data

Version: 1

Publication date: 2 April 2024

DOI: 10.17632/s9bfhswzjb.1

Source:
https://data.mendeley.com/datasets/s9bfhswzjb/1

Declared dataset license: CC BY 4.0

License:
https://creativecommons.org/licenses/by/4.0/

Modifications performed by the RetinaAI project:

- Original image collection selection
- Exact duplicate removal
- Conflicting-label image exclusion
- Pterygium class exclusion
- Near-duplicate assessment
- Similarity-group-aware dataset splitting
- Image preprocessing
- Training-time data augmentation
- Model training and evaluation

No original dataset images are included in this repository.

## 2. External Evaluation Dataset

Dataset: ODIR-5K

Source:
https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k

Usage: External model evaluation only.

The external dataset was not used for model training
or fine-tuning.

External dataset redistribution terms remain unverified.

No external retinal images, patient identifiers or
individual predictions are included in this repository.

## 3. Upstream Pretrained Model References

The following variants were identified as the defaults
in the local timm 1.0.31 installation.

The exact pretrained revisions and training-time timm
versions were not recorded in the archived experiment
configurations.

The references below represent candidate upstream
sources rather than fully verified training provenance.

### MobileNetV2

Variant: mobilenetv2_100.ra_in1k

Declared license: Apache-2.0

https://huggingface.co/timm/mobilenetv2_100.ra_in1k

### InceptionV3

Variant: inception_v3.tv_in1k

Declared license: Apache-2.0

https://huggingface.co/timm/inception_v3.tv_in1k

### ResNet50

Variant: resnet50.a1_in1k

Declared license: Apache-2.0

https://huggingface.co/timm/resnet50.a1_in1k

### Vision Transformer

Variant: vit_base_patch16_224.augreg2_in21k_ft_in1k

Declared license: Apache-2.0

https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k

### Swin Transformer

Variant: swin_tiny_patch4_window7_224.ms_in1k

Declared license: MIT

https://huggingface.co/timm/swin_tiny_patch4_window7_224.ms_in1k

Original Swin Transformer project:
https://github.com/microsoft/Swin-Transformer

## 4. Software Frameworks

PyTorch:
https://github.com/pytorch/pytorch

timm:
https://github.com/huggingface/pytorch-image-models

Safetensors:
https://github.com/huggingface/safetensors

Hugging Face Hub:
https://github.com/huggingface/huggingface_hub

Streamlit:
https://github.com/streamlit/streamlit

## 5. License References

Apache License 2.0:
https://www.apache.org/licenses/LICENSE-2.0

MIT License:
https://opensource.org/license/mit

CC BY 4.0:
https://creativecommons.org/licenses/by/4.0/

These references do not replace applicable original
copyright notices or upstream license files.

## 6. Redistribution Status

Public redistribution clearance is pending.

The project must retain applicable upstream copyright
and license notices and resolve remaining provenance
and third-party rights questions before public release.

The project's own distribution license has not yet
been selected.
## 7. Training Provenance Audit

Audit date: 29 November 2026

All seven original experiment configurations were recovered
from archived Colab and Kaggle training outputs.

The archived configurations confirm the model architectures,
pretrained initialization settings and training parameters.

A search of available local training records recovered
timm version 1.0.31 from the Phase 11 application environment.

The exact training-time timm versions, upstream checkpoint
revisions and original pretrained weight hashes could not
be established from the available local records.

All seven fine-tuned inference checkpoints passed SHA-256
integrity verification and stored export equivalence checks.

No retraining or checkpoint modification was performed.

Distribution clearance remains pending.
## 8. Original Training Notebook Audit

Audit date: 29 November 2026

The original Colab and Kaggle training notebooks were
recovered and inspected without executing training cells.

Colab:
- Total cells: 45
- Cells with saved outputs: 44
- Matching pretrained repository references: None

Kaggle:
- Total cells: 164
- Cells with saved outputs: 0
- Source reference: timm/resnet50.a1_in1k

The ResNet50 source reference is consistent with the
local pretrained configuration audit.

Exact upstream checkpoint revisions and training-time
library versions remain unverified.

No retraining or model modification was performed.

## 9. Private Hosting Authorization and Verification

Date: 30 November 2026

The project team confirmed authorization for private
hosting and reported verification of applicable hosting
permissions and retention of required license notices.

All seven model checkpoints were uploaded to the private
RetinaAI-Models repository.

Remote artifact integrity and reference inference
equivalence tests passed.

Exact historical upstream pretrained checkpoint revisions
remain unverified.

Private hosting authorization does not establish public
redistribution clearance. Public release remains pending.

## 10. Additional Software Dependencies

The RetinaAI application uses the following
third-party software projects.

### Application Frameworks

- FastAPI
  https://github.com/fastapi/fastapi

- Uvicorn
  https://github.com/encode/uvicorn

- Starlette
  https://github.com/encode/starlette

- Pydantic
  https://github.com/pydantic/pydantic

### Machine Learning and Data Processing

- TorchVision
  https://github.com/pytorch/vision

- NumPy
  https://github.com/numpy/numpy

- Pandas
  https://github.com/pandas-dev/pandas

- SciPy
  https://github.com/scipy/scipy

- Scikit-learn
  https://github.com/scikit-learn/scikit-learn

- OpenCV
  https://github.com/opencv/opencv

- Pillow
  https://github.com/python-pillow/Pillow

- Albumentations
  https://github.com/albumentations-team/albumentations

- Scikit-image
  https://github.com/scikit-image/scikit-image

### Explainability and Visualization

- PyTorch Grad-CAM
  https://github.com/jacobgil/pytorch-grad-cam

- Matplotlib
  https://github.com/matplotlib/matplotlib

- Seaborn
  https://github.com/mwaskom/seaborn

- Plotly
  https://github.com/plotly/plotly.py

### Authentication and Reporting

- pwdlib
  https://github.com/frankie567/pwdlib

- Argon2-cffi
  https://github.com/hynek/argon2-cffi

- SQLite
  https://www.sqlite.org/

- ReportLab
  https://www.reportlab.com/

### Documentation

- Mermaid
  https://mermaid.js.org/

- Shields.io
  https://shields.io/

Exact installed dependency versions are recorded
in the project requirements files.

This acknowledgement is not an exhaustive
third-party license inventory.

Each dependency remains subject to its own
applicable license and copyright terms.

## 11. Source Repository Distribution Scope

The RetinaAI source repository is intended to
contain reviewed application code, machine learning
implementations, configuration files, documentation,
automated tests and approved aggregate research results.

The following resources are excluded:

- Original retinal image datasets.
- Trained model weight files.
- Individual prediction records.
- Private model verification tensors.
- Runtime databases.
- Saved research images.
- Authentication credentials.
- Original private training notebooks.
- Private backup archives.

The source repository and model repository
are maintained separately.

Access to the source repository does not
automatically grant access to the private
model repository.

## 12. Source-Code Licensing Status

The project team's final source-code distribution
license has not yet been selected.

No public open-source license is granted by
this attribution document.

Third-party components retain their respective
copyright and license terms.

The project team's private model hosting
authorization does not constitute authorization
for unrestricted public redistribution.

Before public release, the project maintainers
must review:

- Source-code ownership and contributor permissions.
- Third-party software license obligations.
- Applicable upstream copyright notices.
- Dataset usage and redistribution permissions.
- Pretrained checkpoint provenance.
- Trained model redistribution permissions.
- Research output publication permissions.

## 13. Research Integrity

The RetinaAI project preserves the original
trained model parameters and experimental results.

Model export, private hosting and application
integration did not involve additional training.

The published research documentation must
distinguish internal evaluation, external
generalization, numerical inference verification
and application software testing.

No claim of clinical validation is made.

## 14. Attribution Maintenance

This attribution document records available
third-party references and known provenance
limitations.

It must be updated when dependencies, datasets,
pretrained models or distribution arrangements
change.

Original applicable license and copyright notices
must be preserved where required.

This document does not replace those notices.

Last updated: 1 December 2026.
