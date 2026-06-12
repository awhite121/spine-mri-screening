# Notebook Flow

The cleaned notebooks are organized to tell a professional modeling story.

## 00 — Project overview

Explains the full project objective, workflow, results snapshot, and portfolio framing.

## 01 — ResNet18 baseline

Starts with a transfer learning baseline. This establishes the first benchmark and exposes the class imbalance problem.

## 02 — Multi-slice ResNet18 + Transformer

Moves from a single representative slice to a fixed-size 15-slice study bag. ResNet18 encodes each slice and a transformer aggregates across slices for study-level prediction.

## 03 — Swin / Hugging Face experiment

Shows experimentation with a modern transformer image model. This should be framed as exploratory rather than the final approach.

## 04 — MedSAM ROI classifier

Uses known coordinates to prompt MedSAM, crop spinal ROIs, and train a classifier on ROI crops. This is one of the strongest notebooks because it makes the model focus on relevant anatomy.

## 05 — Auto localizer → MedSAM → classifier

Closest to real inference. Instead of assuming known x/y coordinates, a localizer predicts them, MedSAM uses the prediction as a prompt, and the classifier makes downstream severe/not-severe predictions.
