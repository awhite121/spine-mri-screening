# AI-Assisted Spine MRI Screening for Severe Spinal Canal Stenosis

> Deep learning pipeline for study-level lumbar spine MRI screening using DICOM preprocessing, transfer learning, transformer-based multi-slice aggregation, MedSAM-assisted ROI localization, and threshold tuning.

## Project summary

This project explores whether deep learning can help pre-screen lumbar spine MRI studies for severe spinal canal stenosis. The workflow starts with raw DICOM MRI slices, converts them into model-ready image tensors, trains baseline and study-level models, then improves clinical focus by using MedSAM to isolate spinal regions of interest before classification.

The final version is framed as **clinical decision support**: a system that can prioritize or flag studies for human review, not replace radiologists.

## Why this matters

Lumbar spine MRI studies contain many slices, views, and anatomical levels. A model trained on a single image can miss the broader study context. This repo shows a progression from simple image classification toward a more realistic screening pipeline that considers multiple slices, localization, ROI segmentation, and study-level aggregation.

## Modeling progression

```mermaid
flowchart LR
    A[Raw DICOM MRI slices] --> B[DICOM loading, normalization, tensor conversion]
    B --> C[ResNet18 baseline]
    B --> D[15-slice study bags]
    D --> E[ResNet18 encoder + Transformer aggregator]
    B --> F[Known coordinate prompts]
    F --> G[MedSAM ROI segmentation]
    G --> H[ROI ResNet18 classifier]
    B --> I[XY localizer]
    I --> J[Predicted MedSAM prompt]
    J --> G
    H --> K[Slice probabilities]
    K --> L[Study-level aggregation]
    L --> M[Severe stenosis risk flag]
```

## Repository structure

```text
spine-mri-screening-github/
├── notebooks/
│   ├── 00_project_overview.ipynb
│   ├── 01_resnet18_transfer_learning_baseline.ipynb
│   ├── 02_multislice_resnet18_transformer.ipynb
│   ├── 03_swin_transformer_finetuning_experiment.ipynb
│   ├── 04_medsam_roi_resnet18_classifier.ipynb
│   ├── 05_auto_localizer_medsam_inference_pipeline.ipynb
│   └── archive/
├── src/spine_mri/
├── reports/
├── docs/
├── data/
├── models/
├── requirements.txt
└── .gitignore
```

## Results snapshot

| Stage | Evaluation level | Key result | Why it matters |
|---|---:|---:|---|
| ResNet18 transfer learning baseline | Slice/study proxy | Best accuracy checkpoint: **0.9047 accuracy** | Establishes a strong first benchmark but still relies on a simpler slice-based setup. |
| ResNet18 high-recall checkpoint | Slice/study proxy | **0.9310 recall** | Demonstrates threshold/model behavior when missing severe cases is costly. |
| Multi-slice ResNet18 + Transformer | Study-level | **0.8174 accuracy**, **0.7907 severe recall**, **0.6018 severe F1** | Treats each MRI study as a sequence/bag of slices rather than a single image. |
| MedSAM ROI + ResNet18 classifier | Study-level | **0.916 AUROC**, **0.673 AP** | Shows that focusing on spinal ROIs improves ranking quality under class imbalance. |
| Auto localizer + MedSAM + classifier | Study-level | **0.872 accuracy**, **0.857 AUROC**, **0.615 AP** | Closest to deployment because the ROI prompt is predicted instead of given. |

## Technical highlights

- Converted DICOM MRI slices into model-ready image tensors.
- Used leakage-safe train/validation/test splitting by `study_id`.
- Handled class imbalance with weighted losses, precision/recall/F1 tracking, AUROC, and Average Precision.
- Built a ResNet18 baseline and a multi-slice transformer aggregation model.
- Used MedSAM to crop spinal regions of interest before classification.
- Trained an XY localizer to predict prompt coordinates for inference-time ROI generation.
- Aggregated slice-level predictions into study-level severe-risk scores.
- Added threshold analysis for screening-style tradeoffs between recall and precision.

## Notebook guide

Start with `notebooks/00_project_overview.ipynb`, then read the numbered notebooks in order.

| Notebook | Purpose |
|---|---|
| `01_resnet18_transfer_learning_baseline.ipynb` | Transfer learning baseline using ResNet18. |
| `02_multislice_resnet18_transformer.ipynb` | Study-level model using fixed 15-slice bags and transformer aggregation. |
| `03_swin_transformer_finetuning_experiment.ipynb` | Experimental Hugging Face image-classification fine-tuning path. |
| `04_medsam_roi_resnet18_classifier.ipynb` | MedSAM ROI generation and ROI-based classifier training. |
| `05_auto_localizer_medsam_inference_pipeline.ipynb` | End-to-end inference pipeline with coordinate prediction, MedSAM segmentation, ROI classification, and study aggregation. |

## Data access

The original medical imaging data and labels are not included in this repository. The notebooks expect a private data source with a structure similar to:

```text
data/
├── df_final.csv
├── train_label_coordinates.csv
└── train_images/
    └── <study_id>/<series_id>/<instance_number>.dcm
```

Do not commit protected health information, DICOM files, private labels, model checkpoints, credentials, or cloud bucket secrets.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For cloud-hosted DICOM data, authenticate separately through your cloud provider. Credentials should be stored outside the repo.

## Example usage

```python
from spine_mri.dicom_io import load_dicom_uint8
from spine_mri.evaluation import binary_classification_report
from spine_mri.preprocessing import sample_fixed_slices
```

The notebooks contain the full experimental workflows. The `src/` package stores reusable utilities that make the repo cleaner and easier to extend.

## Limitations

- This is an academic/portfolio project, not a validated medical device.
- The original dataset is private and not distributed here.
- Results depend on the exact data split, preprocessing, model checkpoint, and threshold used.
- External validation on new institutions/scanners would be required before any clinical use.
- The intended use is triage/support for human review, not autonomous diagnosis.

## Interview explanation

> I built a study-level deep learning pipeline for lumbar spine MRI screening. The project started with DICOM preprocessing and a ResNet18 baseline, then moved into multi-slice modeling with transformer aggregation. To make the model focus on clinically relevant anatomy, I integrated MedSAM to crop spinal regions of interest and trained an ROI classifier. The final workflow predicts x/y coordinates, uses those as MedSAM prompts, classifies ROI crops, and aggregates slice predictions into a study-level severe stenosis risk score.

## Ethics note

Medical AI should be evaluated carefully and used responsibly. This repo is for education and portfolio demonstration. It should not be used for diagnosis or treatment decisions.
