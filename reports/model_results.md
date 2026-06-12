# Model Results

| Notebook | Model / stage | Evaluation level | Key result |
|---|---|---:|---|
| 01 | ResNet18 baseline, fine-tuned | Slice/study proxy | Best accuracy checkpoint: 0.9047 accuracy, 0.7000 precision, 0.8046 recall |
| 01 | ResNet18 baseline, high-recall checkpoint | Slice/study proxy | 0.9310 recall, 0.8560 accuracy, 0.5548 precision |
| 02 | ResNet18 + Transformer aggregation | Study-level | 0.8174 accuracy, 0.4857 severe precision, 0.7907 severe recall, 0.6018 severe F1 |
| 04 | MedSAM ROI + ResNet18 classifier | Study-level | 0.916 AUROC, 0.673 Average Precision |
| 05 | XY localizer | Coordinate localization | 42.65 px mean error, 28.31 px median error, 61.2% within 40 px |
| 05 | Localizer + MedSAM + ROI classifier | Study-level | 0.872 accuracy, 0.568 F1, 0.857 AUROC, 0.615 Average Precision |

## Interpretation

The results show that the model can learn useful severe/non-severe signal, but the more important contribution is the pipeline design. The project moves from a single-slice baseline toward a workflow that more closely resembles how an MRI study would be processed: localize anatomy, crop the relevant region, classify slices, and aggregate to a study-level decision.

## What to emphasize publicly

- Leakage-safe splits by `study_id`
- ROI-based modeling using MedSAM
- Class imbalance handling
- Threshold tuning for screening use cases
- Study-level aggregation rather than only single-image prediction
