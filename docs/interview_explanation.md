# Interview Explanation

## 30-second version

I built an AI-assisted screening pipeline for lumbar spine MRI studies. The project started with DICOM preprocessing and a ResNet18 transfer learning baseline, then moved into multi-slice study-level modeling using a transformer aggregator. To improve clinical focus, I integrated MedSAM to crop spinal regions of interest and trained a classifier on those ROI crops. The final pipeline predicts x/y coordinates, uses those predictions as MedSAM prompts, classifies the cropped ROI, and aggregates slice-level predictions into a study-level severe stenosis risk score.

## 90-second version

The problem was that MRI studies are not just one image — they are collections of slices, and the clinically relevant signal can be localized around specific spinal anatomy. I started by converting DICOM files into model-ready tensors and training a ResNet18 baseline to understand class imbalance and performance tradeoffs. Then I moved to a multi-slice approach where each study was represented by 15 slices, each slice was encoded with ResNet18, and a transformer aggregated the slice embeddings into a study-level prediction.

The more advanced part was adding localization. I used coordinate labels to prompt MedSAM, generate spinal ROI crops, and train a classifier on those focused regions. Then I trained an XY localizer so that at inference time the model could predict the prompt location itself. The full pipeline became: full MRI slice → predicted x/y → MedSAM segmentation → ROI crop → classifier → study-level aggregation. I evaluated the models with accuracy, precision, recall, F1, AUROC, and Average Precision because the data was imbalanced and recall was especially important for screening.

## Best resume bullet

Built a study-level spine MRI screening pipeline using DICOM preprocessing, ResNet18 transfer learning, transformer-based multi-slice aggregation, MedSAM ROI localization, and threshold tuning to flag severe spinal canal stenosis risk from lumbar MRI studies.

## Technical achievement angle

This was a major technical achievement because I had to learn medical imaging and computer vision concepts that were new to me: DICOM handling, image normalization, tensor conversion, leakage-safe study-level splitting, class imbalance, segmentation-assisted classification, and multi-slice study aggregation. It pushed me beyond standard tabular ML into a more production-like AI pipeline.
