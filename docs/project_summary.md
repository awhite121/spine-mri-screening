# Project Summary

## One-liner

AI-assisted lumbar spine MRI screening pipeline that converts DICOM studies into model-ready tensors, localizes spinal regions of interest with MedSAM, and aggregates slice predictions into study-level severe stenosis risk scores.

## Problem

Lumbar spine MRI studies contain many slices and can be time-consuming to review. Severe spinal canal stenosis is clinically important because narrowing of the spinal canal can compress neural structures. This project explores whether deep learning can help flag high-risk studies for prioritization or second review.

## Approach

1. Load and preprocess DICOM MRI slices.
2. Build a ResNet18 transfer learning baseline.
3. Expand to multi-slice study-level modeling with transformer aggregation.
4. Test a Hugging Face transformer-based image-classification workflow.
5. Use MedSAM to segment/crop spinal regions of interest.
6. Train an ROI classifier.
7. Train an XY localizer so inference does not depend on known coordinates.
8. Aggregate slice predictions to the study level.
9. Evaluate with accuracy, precision, recall, F1, AUROC, and Average Precision.

## Final framing

The most impressive technical story is not simply “I trained a CNN.” The stronger story is that you built a full medical imaging pipeline: DICOM loading, leakage-safe splitting, class imbalance handling, model experimentation, ROI localization, segmentation-assisted classification, threshold tuning, and study-level aggregation.
