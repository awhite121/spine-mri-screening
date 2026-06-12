# Model Card — Spine MRI Severe Stenosis Screening

## Intended use

Educational/portfolio demonstration of a medical imaging screening pipeline. The model is intended to flag possible severe spinal canal stenosis risk for human review in a research setting.

## Not intended for

- Autonomous diagnosis
- Treatment decisions
- Clinical deployment
- Use on patients without rigorous validation, governance, and regulatory review

## Input

Lumbar spine MRI DICOM slices and metadata/labels structured into curated study-level examples.

## Output

Slice-level probabilities and aggregated study-level severe stenosis risk score.

## Evaluation metrics

- Accuracy
- Precision
- Recall
- F1
- AUROC
- Average Precision
- Pixel error for XY localizer

## Risks and limitations

- Model performance may not generalize across institutions, scanner types, protocols, or patient populations.
- Class imbalance means accuracy alone can be misleading.
- ROI localization errors can propagate into classification errors.
- External validation is required before any real-world clinical use.
- Human review remains necessary.
