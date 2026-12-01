
# RetinaAI Research Results

## 1. Evaluation Overview

This document summarizes the original experimental
results obtained during RetinaAI model training,
internal evaluation, external validation and
Grad-CAM explainability analysis.

The reported results are not generated from
subsequent application testing.

No retraining was performed during model export,
Hugging Face integration or application development.

## 2. Internal Evaluation

### Evaluation Dataset

- Total held-out test images: 655.
- Classification categories: 9.
- Evaluation scope: Internal held-out dataset.

### 2.1 Model Comparison

| Model | Accuracy | Macro F1 | Macro ROC-AUC |
|---|---:|---:|---:|
| Custom CNN | 0.691603 | 0.505663 | 0.924624 |
| MobileNetV2 | 0.824427 | 0.793842 | 0.972033 |
| InceptionV3 | 0.858015 | 0.858559 | 0.984177 |
| ResNet50 | 0.856489 | 0.849208 | 0.980551 |
| Vision Transformer | 0.839695 | 0.828221 | 0.978577 |
| Standard Swin | 0.862595 | 0.848082 | 0.987663 |
| Regularized Swin | 0.861069 | 0.858821 | 0.967048 |

### 2.2 Highest Observed Internal Performance

| Metric | Model | Result |
|---|---|---:|
| Accuracy | Standard Swin | 86.26% |
| Macro F1-score | Regularized Swin | 85.88% |
| Macro ROC-AUC | Standard Swin | 0.987663 |

The highest observed metric does not independently
establish statistically significant superiority.

### 2.3 Internal Performance Interpretation

Standard Swin achieved the highest observed
classification accuracy and macro ROC-AUC.

Regularized Swin achieved the highest observed
macro F1-score, although its performance was
closely comparable to InceptionV3.

The results indicate that the regularized
configuration changes the balance of classification
performance rather than uniformly improving
all evaluation metrics.

## 3. Training Summary

| Model | Best Epoch | Total Epochs |
|---|---:|---:|
| Custom CNN | 24 | 25 |
| MobileNetV2 | 17 | 22 |
| InceptionV3 | 13 | 18 |
| ResNet50 | 22 | 25 |
| Vision Transformer | 24 | 25 |
| Standard Swin | 14 | 19 |
| Regularized Swin | 18 | 23 |

## 4. Internal Statistical Comparisons

Paired similarity-group bootstrap analysis was
performed using 5,000 iterations.

### 4.1 Regularized Swin vs Standard Swin

| Metric | Difference (pp) | 95% CI (pp) |
|---|---:|---|
| Accuracy | -0.152672 | [-2.486657, 2.134228] |
| Macro F1-score | +1.073825 | [-2.620322, 4.850960] |

### 4.2 Regularized Swin vs InceptionV3

| Metric | Difference (pp) | 95% CI (pp) |
|---|---:|---|
| Macro F1-score | +0.026146 | [-3.692040, 3.833077] |

The confidence intervals include zero.

Statistically significant internal superiority
of regularized Swin was not established.

Here, pp denotes percentage points.

## 5. External Generalization Results

### Evaluation Scope

- Dataset: ODIR-5K.
- Primary evaluation images: 4,615.
- Reference categories: 4.
- Model output categories: 9.
- Patient identifiers in primary cohort: 2,731.

### 5.1 External Model Comparison

| Model | Accuracy | Macro F1 | Macro ROC-AUC |
|---|---:|---:|---:|
| Custom CNN | 0.105742 | 0.115574 | 0.514172 |
| MobileNetV2 | 0.267822 | 0.246457 | 0.616612 |
| InceptionV3 | 0.266089 | 0.273088 | 0.663840 |
| ResNet50 | 0.243987 | 0.245629 | 0.639145 |
| Vision Transformer | 0.183099 | 0.193424 | 0.602358 |
| Standard Swin | 0.213651 | 0.235761 | 0.652286 |
| Regularized Swin | 0.231853 | 0.243528 | 0.662543 |

### 5.2 External Majority-Class Baseline

The Healthy category contains 2,805 images in
the primary external cohort.

The corresponding majority-class accuracy
baseline is approximately 60.78%.

All seven evaluated models performed below
this accuracy baseline.

### 5.3 Internal and External Accuracy Comparison

| Model | Internal (%) | External (%) |
|---|---:|---:|
| Custom CNN | 69.16 | 10.57 |
| MobileNetV2 | 82.44 | 26.78 |
| InceptionV3 | 85.80 | 26.61 |
| ResNet50 | 85.65 | 24.40 |
| Vision Transformer | 83.97 | 18.31 |
| Standard Swin | 86.26 | 21.37 |
| Regularized Swin | 86.11 | 23.19 |

The internal and external cohorts have different
reference category coverage and class distributions.

The comparison illustrates substantial performance
degradation but should not be interpreted as a
fully controlled measurement of domain shift.

### 5.4 Matched-Category Internal Reference

A matched-category internal reference cohort
containing 534 images was additionally evaluated.

| Model | Matched Internal Accuracy (%) |
|---|---:|
| Custom CNN | 78.65 |
| MobileNetV2 | 83.52 |
| InceptionV3 | 85.96 |
| ResNet50 | 86.70 |
| Vision Transformer | 86.14 |
| Standard Swin | 86.89 |
| Regularized Swin | 85.77 |

Substantial degradation remains when comparing
the matched-category internal reference with
the external cohort.

## 6. External Statistical Comparison

### Regularized Swin vs Standard Swin

| Metric | Difference (pp) | 95% CI (pp) |
|---|---:|---|
| Accuracy | +1.8202 | [0.8014, 2.8411] |
| Macro F1-score | +0.7767 | [-0.2874, 1.8495] |
| Macro recall | -0.4223 | [-2.3742, 1.4530] |

The external accuracy difference favors the
regularized Swin configuration.

However, the corresponding macro F1 and macro
recall intervals include zero.

The results therefore do not establish consistent
overall generalization superiority.

## 7. Grad-CAM Evaluation

### Evaluation Configuration

- Models: Standard and Regularized Swin.
- Shared reference images: 27.
- Selection: Mutually correctly classified images.
- Target layer: layers.3.blocks.1.norm1.
- Native heatmap resolution: 7 x 7.
- Default overlay opacity: 0.4.

### 7.1 Perturbation-Based Deletion Results

| Metric | Standard Swin | Regularized Swin |
|---|---:|---:|
| Mean most-relevant-minus-random deletion score | 0.105695 | 0.021932 |
| Positive deletion score | 19/27 | 10/27 |
| Mean background activation ratio | 0.300188 | 0.282097 |

The standard model demonstrated a larger average
difference between most-relevant and random
deletion under the evaluated protocol.

Regularized Swin exhibited a somewhat lower
background activation ratio.

These results do not establish consistent
explanation superiority for regularized Swin.

The selected mutually correct images represent
a restricted explanation evaluation subset.

## 8. Application Inference Benchmark

CPU forward-pass measurements from the original
application benchmark are summarized below.

| Model | Mean Forward Time (ms) |
|---|---:|
| Custom CNN | 29.06 |
| MobileNetV2 | 30.22 |
| InceptionV3 | 168.60 |
| ResNet50 | 120.42 |
| Vision Transformer | 349.94 |
| Standard Swin | 193.28 |
| Regularized Swin | 207.28 |

These values are specific to the tested hardware,
software environment and benchmark configuration.

They are not complete browser-to-server response
times or universal deployment performance estimates.

## 9. Inference Artifact Verification

| Verification metric | Result |
|---|---|
| Exported models | 7/7 |
| Export format | FP32 Safetensors |
| Model artifact files | 21 |
| Remote artifact integrity | 21/21 passed |
| Exact remote reference logit matches | 7/7 |
| Maximum observed logit difference | 0.0 |
| Retraining during export | No |
| Original checkpoints modified | No |

The artifact verification establishes reproducible
reference inference in the tested environments.

It does not establish clinical accuracy.

## 10. Application Regression Results

| Environment | Suites Passed | Reported Checks |
|---|---:|---:|
| Phase 11 local application | 10/10 | 135/135 |
| Phase 12 hybrid integration | 10/10 | 135/135 |
| Phase 13 fresh Windows validation | 10/10 | 135/135 |

The Phase 13 validation also confirmed:

- Successful CPU dependency installation.
- Headless OpenCV compatibility.
- Exact reference inference for all seven models.
- Nine-class preprocessing verification.
- Nine-class augmentation verification.
- Data pipeline consistency.
- Successful Streamlit dependency imports.

The application regression tests were conducted
in local-only loading mode.

Remote-mode application functionality was
verified separately using cached remote-origin
model weights.

## 11. Principal Research Findings

1. Swin Transformer architectures achieved
   competitive internal classification results.

2. Standard Swin achieved the highest observed
   internal accuracy and macro ROC-AUC.

3. Regularized Swin achieved the highest observed
   internal macro F1-score.

4. Internal statistical analysis did not establish
   significant superiority of regularized Swin.

5. All seven models exhibited substantial external
   generalization degradation.

6. Regularized Swin demonstrated higher external
   accuracy than standard Swin, but consistent
   improvement across evaluation metrics was
   not established.

7. Grad-CAM evaluation revealed different
   explanation characteristics rather than
   consistent superiority of regularized Swin.

8. Model export and hybrid hosting preserved
   numerical inference behavior.

## 12. Conclusion

The research demonstrates the feasibility of
integrating multi-model retinal image classification,
transformer-based explainability, external evaluation
and reproducible model inference within a unified
research application.

The results also demonstrate the importance of
evaluating medical imaging models beyond their
original dataset.

Despite promising internal classification
performance, the substantial degradation observed
during external evaluation prevents claims of
reliable clinical generalization.

Additional patient-aware evaluation, independent
training repetitions, domain adaptation, probability
calibration and clinical validation are required.

## 13. Results Preservation

The portable aggregate research results used by
the FastAPI application are maintained in:

    webapp/data/research_results.json

Original research archives, individual predictions,
verification tensors and raw retinal images remain
outside the source repository.

The scientific results must not be replaced by
subsequent software integration benchmarks.

## 14. Disclaimer

All findings are intended for academic research.

RetinaAI has not been clinically validated and
must not be used for medical diagnosis.
