
# RetinaAI Research Methodology

## 1. Research Title

Explainable Multi-Class Retinal Disease Classification
Using Swin Transformer: Regularized Training,
Cross-Dataset Generalization, and Grad-CAM Analysis.

## 2. Research Objectives

The primary objectives of this research are:

1. Develop a nine-class retinal image classification
   framework.

2. Compare convolutional neural networks and
   transformer-based architectures.

3. Investigate the effect of regularized training
   on Swin Transformer performance.

4. Evaluate classification performance using
   held-out internal data.

5. Investigate cross-dataset generalization using
   an independent external dataset.

6. Evaluate model explanations using Grad-CAM.

7. Develop a reproducible research application
   for interactive inference and visualization.

## 3. Overall Research Framework

```mermaid
flowchart TD
    A[Original Retinal Dataset] --> B[Dataset Audit]
    B --> C[Exact Duplicate Detection]
    C --> D[Conflicting Label Exclusion]
    D --> E[Near-Duplicate Analysis]
    E --> F[SSIM Verification]
    F --> G[Final Cleaned Dataset]
    G --> H[Similarity Group Aware Splitting]

    H --> I[Training Dataset]
    H --> J[Validation Dataset]
    H --> K[Internal Test Dataset]

    I --> L[Preprocessing and Augmentation]
    L --> M[Seven Model Experiments]
    J --> M

    M --> N[Best Model Checkpoints]

    N --> O[Internal Evaluation]
    K --> O

    N --> P[External Evaluation]
    Q[ODIR-5K External Dataset] --> P

    N --> R[Grad-CAM Analysis]

    O --> S[Statistical Analysis]
    P --> S

    S --> T[Research Findings]
    R --> T

    N --> U[Verified Safetensors Export]
    U --> V[RetinaAI Application]
```

## 4. Dataset Description

### 4.1 Internal Dataset

The internal dataset is derived from the Eye Disease
Image Dataset published on Mendeley Data.

Dataset DOI:

10.17632/s9bfhswzjb.1

The original image collection contained 5,335 images
distributed across ten categories.

Only the original image collection was considered
for the dataset preparation pipeline.

### 4.2 Original Class Distribution

| Category | Images |
|---|---:|
| Central Serous Chorioretinopathy | 101 |
| Diabetic Retinopathy | 1,509 |
| Disc Edema | 127 |
| Glaucoma | 1,349 |
| Healthy | 1,024 |
| Macular Scar | 444 |
| Myopia | 500 |
| Pterygium | 17 |
| Retinal Detachment | 125 |
| Retinitis Pigmentosa | 139 |
| Total | 5,335 |

The dataset exhibits considerable class imbalance.

Pterygium was excluded because of its very small
sample count and its distinction from the retinal
conditions targeted by this investigation.

## 5. Dataset Auditing and Cleaning

### 5.1 Image Readability Verification

All original images were examined for readability
and valid image decoding.

The audit identified 5,335 readable images.

### 5.2 Exact Duplicate Detection

SHA-256 fingerprints were calculated to identify
byte-identical image files.

| Audit parameter | Count |
|---|---:|
| Readable images | 5,335 |
| Unique image hashes | 4,851 |
| Duplicate groups | 470 |
| Same-class duplicate groups | 6 |
| Cross-class duplicate groups | 464 |

Cross-class duplicate groups indicate ambiguous or
conflicting single-label annotations.

All images belonging to identified exact conflicting
label groups were excluded from the cleaned dataset.

### 5.3 Initial Dataset Exclusions

| Exclusion reason | Images |
|---|---:|
| Pterygium category | 17 |
| Exact conflicting-label images | 942 |
| Redundant same-class copies | 6 |
| Total initial exclusions | 965 |
| Initially cleaned dataset | 4,370 |

### 5.4 Near-Duplicate Analysis

Perceptual hashing was applied to the initially
cleaned dataset.

Configuration:

- Perceptual hash length: 64 bits.
- Maximum candidate Hamming distance: 4.
- Images examined: 4,370.

| Parameter | Count |
|---|---:|
| Candidate image pairs | 6,814 |
| Same-class candidate pairs | 2,777 |
| Cross-class candidate pairs | 4,037 |
| Unique images involved | 1,799 |

Perceptual similarity was treated as a candidate
identification mechanism rather than definitive
evidence of image duplication.

### 5.5 Structural Similarity Verification

Structural Similarity Index Measure (SSIM) was used
to assess perceptual hash candidate pairs.

Candidate images were compared at a standardized
resolution of 256 pixels.

| Verification category | Pairs |
|---|---:|
| High similarity, SSIM >= 0.98 | 72 |
| Additional review | 104 |
| Lower similarity | 6,638 |
| Total | 6,814 |

Among the 72 high-similarity pairs:

- Same-class pairs: 68.
- Cross-class pairs: 4.

Visual comparison artifacts were generated for
176 candidate pairs selected for review.

Four high-similarity conflicting-label pairs
were excluded, removing eight additional images.

### 5.6 Final Dataset

| Dataset preparation stage | Images |
|---|---:|
| Original collection | 5,335 |
| Initial exclusions | 965 |
| Initially cleaned dataset | 4,370 |
| Additional exclusions | 8 |
| Final cleaned dataset | 4,362 |
| Total excluded images | 973 |

The final dataset contains nine classification
categories.

## 6. Similarity Group Construction

Related images were assigned similarity-group
identifiers to reduce image-level information leakage
between training, validation and testing subsets.

| Group statistic | Value |
|---|---:|
| Final dataset images | 4,362 |
| Independent similarity groups | 4,193 |
| Multi-image groups | 165 |
| Images in multi-image groups | 334 |
| Mixed-label groups | 15 |
| Largest group | 5 images |

Similarity-group construction does not establish
patient-level identity or independence.

## 7. Dataset Splitting

A similarity-group-aware splitting strategy was used.

The dataset split seed was 66.

| Dataset split | Images | Percentage |
|---|---:|---:|
| Training | 3,058 | 70.11% |
| Validation | 649 | 14.88% |
| Internal testing | 655 | 15.02% |
| Total | 4,362 | 100% |

Percentages are independently rounded.

### 7.1 Leakage Verification

The following checks were performed:

- No overlapping image paths between splits.
- No overlapping exact SHA-256 image fingerprints.
- No overlapping similarity-group identifiers.
- All final images assigned to a split.
- All nine categories represented in each split.

Patient-level leakage could not be fully assessed
because patient identifiers were unavailable.


### 7.2 Verified Classwise Dataset Distribution

| Category | Cleaned | Final | Training | Validation | Testing |
|---|---:|---:|---:|---:|---:|
| CSCR | 80 | 80 | 54 | 14 | 12 |
| Diabetic Retinopathy | 1448 | 1447 | 1023 | 206 | 218 |
| Disc Edema | 108 | 108 | 79 | 14 | 15 |
| Glaucoma | 990 | 988 | 694 | 153 | 141 |
| Healthy | 823 | 821 | 566 | 130 | 125 |
| Macular Scar | 352 | 352 | 243 | 54 | 55 |
| Myopia | 321 | 319 | 223 | 46 | 50 |
| Retinal Detachment | 120 | 119 | 82 | 17 | 20 |
| Retinitis Pigmentosa | 128 | 128 | 94 | 15 | 19 |
| Total | 4370 | 4362 | 3058 | 649 | 655 |

The final dataset distribution was verified against
the original saved dataset manifest and all three
dataset split manifests on 1 December 2026.

All 36 dataset consistency checks passed.

The final distribution matches the original research
visualization and saved aggregate distribution report.

The selected dataset split seed was 66, obtained
through a search of 300 candidate seeds.

The selected split balance score was approximately
0.015406.

No original datasets were modified, and no dataset
splits were regenerated during this verification.

Patient-level independence remains unestablished.


## 8. Classification Categories

| Label | Category |
|---:|---|
| 0 | Central Serous Chorioretinopathy |
| 1 | Diabetic Retinopathy |
| 2 | Disc Edema |
| 3 | Glaucoma |
| 4 | Healthy |
| 5 | Macular Scar |
| 6 | Myopia |
| 7 | Retinal Detachment |
| 8 | Retinitis Pigmentosa |

The same class mapping is used during training,
evaluation, model export and application inference.

## 9. Image Preprocessing

The preprocessing pipeline prepares retinal images
for deep learning model input.

The pipeline includes:

1. Image decoding.
2. Retinal region cropping.
3. Image resizing.
4. Model-compatible normalization.
5. Tensor conversion.

Most evaluated models use a 224 x 224 input
resolution.

InceptionV3 uses a 299 x 299 input resolution.

### Preprocessing Workflow

```mermaid
flowchart LR
    A[Color Fundus Image] --> B[Image Decoding]
    B --> C[Retinal Region Crop]
    C --> D[Resize]
    D --> E[Normalization]
    E --> F[Input Tensor]
```

Preprocessing consistency was verified across
all nine classification categories.

## 10. Data Augmentation

Training-time data augmentation was implemented to
introduce image variation and reduce overfitting.

Validation and testing use deterministic preprocessing
rather than random training-time transformations.

The augmentation implementation was verified across
all nine categories.

The exact transformation configuration is maintained
in the source code and training configuration.

## 11. Class Imbalance Handling

The dataset contains substantial differences in
class representation.

Class weights were calculated from the training
dataset using inverse-frequency balancing.

For class c:

    w_c = N / (C * n_c)

Where:

- N is the total number of training samples.
- C is the number of classification categories.
- n_c is the number of training samples in class c.

The regularized Swin experiment incorporates
class-weighted classification loss.

Class weights are calculated from training data,
not the external evaluation dataset.

## 12. Comparative Model Architectures

Seven model experiments were investigated.

| Experiment | Architecture | Parameters |
|---|---|---:|
| EXP01 | Custom CNN | 422,953 |
| EXP02 | MobileNetV2 | 2,235,401 |
| EXP03 | InceptionV3 | 21,804,009 |
| EXP04 | ResNet50 | 23,526,473 |
| EXP05 | Vision Transformer | 85,805,577 |
| EXP06 | Standard Swin-Tiny | 27,526,275 |
| EXP07 | Regularized Swin-Tiny | 27,526,275 |

The comparison includes conventional CNNs,
efficient CNN architectures and transformer-based
image classification architectures.

Pretrained initialization was used for applicable
architectures.

Exact historical upstream pretrained checkpoint
revisions were not retained.

## 13. Training Methodology

Model training was performed in cloud GPU
environments using PyTorch.

The experimental framework supports:

- Model-specific input configurations.
- Training and validation data loaders.
- Configurable classification loss.
- Optimizer configuration.
- Checkpoint saving.
- Training resumption.
- Validation-based model selection.
- Early stopping.

Training was conducted for up to 25 epochs.

### 13.1 Standard and Regularized Swin

| Configuration | Standard | Regularized |
|---|---:|---:|
| Learning rate | 0.0001 | 0.0001 |
| Dropout | 0.3 | 0.5 |
| Weight decay | 0.0001 | 0.001 |
| Class-weighted loss | No | Yes |
| Label smoothing | 0.0 | 0.1 |
| Batch size | 16 | 16 |
| Training seed | 42 | 42 |
| Early stopping patience | 5 | 5 |
| Optimizer | AdamW | AdamW |

The regularized Swin experiment combines increased
dropout, increased weight decay, class-weighted
loss and label smoothing.

The individual contribution of each modification
was not isolated through ablation experiments.

## 14. Internal Model Evaluation

The internal evaluation uses the held-out test
dataset containing 655 images.

The evaluation framework includes:

- Accuracy.
- Macro precision.
- Macro recall.
- Macro F1-score.
- Classwise classification metrics.
- Confusion matrices.
- ROC-AUC analysis.
- Precision-recall analysis.

Macro-averaged metrics are particularly relevant
because of the imbalanced class distribution.

The test results are reported separately from
training and validation performance.

## 15. External Generalization Evaluation

### 15.1 External Dataset

ODIR-5K, Ocular Disease Intelligent Recognition,
was used for external evaluation.

The external evaluation investigates the transfer
of models trained on the internal dataset to a
different retinal image collection.

### 15.2 Primary External Cohort

The primary evaluation cohort contains 4,615 images
from four mapped reference categories.

| Category | Images |
|---|---:|
| Diabetic Retinopathy | 1,384 |
| Glaucoma | 199 |
| Healthy | 2,805 |
| Myopia | 227 |
| Total | 4,615 |

The primary cohort represents 2,731 patient identifiers.

The external evaluation retains all nine model
output categories.

Predictions were not renormalized to restrict the
model to the four external reference categories.

An additional 17 images were retained for
exploratory analysis rather than the primary
four-category evaluation.

### 15.3 Generalization Comparison

External evaluation includes:

- Comparison across all seven trained models.
- Comparison with an external majority-class
  baseline.
- Comparison with a matched-category internal
  reference cohort.
- Statistical comparison between standard and
  regularized Swin models.

The external dataset was not used for retraining
the evaluated checkpoints.

Differences in dataset collection, image quality,
label definitions and population characteristics
may contribute to domain shift.

Clinical annotation equivalence and cross-dataset
patient independence were not fully established.

## 16. Statistical Analysis

Paired bootstrap resampling was used to examine
performance differences between selected models.

Internal resampling accounts for similarity groups.

External comparisons account for patient grouping
where available.

The statistical analysis examines observed
differences and corresponding confidence intervals.

The internal bootstrap evaluation used 5,000
resampling iterations.

The reported intervals describe uncertainty within
the available evaluation cohorts.

They do not establish variability across independently
repeated model training experiments.

## 17. Grad-CAM Explainability

Gradient-weighted Class Activation Mapping was
implemented for the two Swin Transformer models.

Target layer:

    layers.3.blocks.1.norm1

Native activation map resolution:

    7 x 7

The native map is resized to the processed
image resolution for visualization.

### Grad-CAM Workflow

```mermaid
flowchart TD
    A[Processed Retinal Image] --> B[Swin Transformer]
    B --> C[Target Class Logit]
    B --> D[Target Layer Activations]
    C --> E[Backward Gradients]
    D --> F[Gradient Weighted Activation Map]
    E --> F
    F --> G[ReLU and Normalization]
    G --> H[Heatmap Resizing]
    H --> I[Image Overlay]
```

The research evaluation includes:

- Qualitative heatmap comparison.
- Background activation measurement.
- Perturbation-based deletion analysis.
- Comparison between standard and regularized Swin.

The shared explainability evaluation includes
27 mutually correctly classified reference images.

Grad-CAM outputs indicate model-associated spatial
activation rather than verified pathological regions.

## 18. Model Export and Deployment Preparation

Original trained checkpoints were exported into
FP32 Safetensors inference artifacts.

The export procedure includes:

- Model configuration preservation.
- Tensor equivalence verification.
- Reference inference verification.
- SHA-256 fingerprint generation.
- Strict model state dictionary loading.

All seven exported models were privately hosted
on Hugging Face following project-team authorization.

Remote artifacts were retrieved and compared with
their verified local counterparts.

All seven remote-origin models reproduced the
stored reference logits exactly in the tested
CPU environment.

The remote inference tests used previously
verified downloaded cache files.

## 19. Research Application

The RetinaAI research application integrates:

- Seven-model classification.
- Nine-class prediction visualization.
- Grad-CAM explanations.
- Comparative research analytics.
- PDF report generation.
- Optional analysis history.
- Local and hybrid model loading.

The application presents the original trained
model results without additional training.

## 20. Methodological Limitations

The main limitations include:

- Class imbalance.
- Limited samples for several retinal conditions.
- Unavailable internal patient identifiers.
- Unestablished patient-level independence.
- Potential annotation differences between datasets.
- Substantial cross-dataset performance degradation.
- Lack of independent multi-seed training evaluation.
- Absence of component-level regularization ablations.
- Limited Grad-CAM spatial resolution.
- Lack of clinically validated lesion annotations.
- Unverified clinical probability calibration.
- Incomplete historical pretrained checkpoint provenance.

The framework is intended for academic research
rather than clinical diagnosis.
