# Init Guide – Computer Vision for Smart Vehicles

This document captures the challenge statement, the dataset snapshot, and an initial execution plan for the MTH423 Object Detection Challenge. Treat it as the single source of truth for onboarding and for tracking early‑stage deliverables.

## 1. Challenge Overview
- **Objective**: Train an object detector that localizes and classifies `pedestrian`, `car`, and `traffic sign` instances in road scenes spanning smart transportation use cases.
- **Deliverable**: For every test image, output one CSV row per detection using `img_name,cls,x1,y1,x2,y2`. Coordinates are absolute pixel positions in the native image resolution.
- **Metric**: Mean Average Precision at IoU 0.5 (mAP@0.5). The public leaderboard and final scoring follow this single-threshold metric.
- **Guardrails** (per `instructions.pdf`): prevent train/test leakage, preserve annotation fidelity during preprocessing, and evaluate strictly on the provided test split.

## 2. Data Inventory

### 2.1 Directory Layout
```
dataset/
  train/
    images/                # 10,000 labeled RGB images
    train_data.json        # annotations (see format below)
  test/
    images/                # 1,990 images without labels
```

### 2.2 Annotation Schema (`dataset/train/train_data.json`)
Each entry is `{ "name": <filename>, "labels": [ { "category": <str>, "box2d": { "x1": ..., "y1": ..., "x2": ..., "y2": ... } }, ... ] }`.
- Bounding boxes are axis-aligned, pixel-space coordinates.
- A single image can host up to 63 labeled objects.

### 2.3 Corpus Statistics (computed 2025-12-03)
- **Train split**: 10,000 images, 116,425 boxes total, average resolution `1280 x 888` (7k images are 1280×960, 3k are 1280×720).
- **Test split**: 1,990 images, average resolution `1280 x 779` (1,500 at 1280×720, 490 at 1280×960).
- **Class distribution**:

| Class        | # Boxes | # Images Containing | Avg Box (w × h) | Avg Area % of Image |
|--------------|--------:|--------------------:|----------------:|--------------------:|
| car          | 85,873  | 9,086               | 101.7 × 87.5 px | 1.46 %              |
| pedestrian   | 11,021  | 3,993               | 42.8 × 104.3 px | 0.58 %              |
| traffic sign | 19,531  | 6,357               | 37.4 × 33.0 px  | 0.15 %              |

### 2.4 Immediate Checks Completed
- Verified train/test image counts match doc expectations.
- Confirmed annotation coverage across all files in `train_data.json`.
- Cross-checked pixel coordinate ranges to ensure boxes fall within corresponding image sizes.

## 3. Evaluation & Submission Rules
- Compute detections at each image’s native size; only convert to normalized values if a model/backend demands it.
- Submission CSV must include a header row and one row per predicted object.
- Use confidence scores internally for NMS, but the submission format itself does **not** include a score column—calibrate thresholds carefully against validation data.

## 4. Execution Plan
1. **Environment Setup**
   - Python 3.12 environment with PyTorch ≥2.3, torchvision, Albumentations, and supporting tooling (numpy, pandas, matplotlib, fiftyone/wandb optional).
   - Create a reproducible `requirements.txt` / `environment.yml` once packages stabilize.

2. **Data Engineering**
   - Convert `train_data.json` into COCO-style and YOLO-format manifests for use with common detectors.
   - Split training data into train/val (e.g., 90/10 stratified by category presence) while maintaining resolution distribution.
   - Implement loaders/augmentations that preserve small-object fidelity (pedestrians and signs occupy <1 % of pixels on average).

3. **Modeling Roadmap**
   - Establish a baseline detector (e.g., YOLOv8n or Faster R-CNN ResNet50) to create a reference mAP@0.5.
   - Iterate with multi-scale training, class-balanced sampling, and augmentation policies (mosaic, HSV, random perspective) suited for traffic imagery.
   - Monitor per-class AP to ensure improvements benefit all categories, not only `car`.

4. **Evaluation & Iteration**
   - Track validation metrics and qualitative samples (false positives/negatives) after every training run.
   - Freeze a release-ready model checkpoint prior to generating the test-set predictions/CSV.
   - Automate CSV generation + sanity checks (bounding box clipping, duplicate suppression).

5. **Documentation & Reproducibility**
   - Log every experiment configuration.
   - Store preprocessing scripts and notebook conversions under version control.
   - Keep this `init.md` updated as milestones are completed (add links to reports, checkpoints, and submission files).

## 5. Immediate Next Actions
1. Stand up the ML environment (vEnv/conda + requirements skeleton).
2. Build the data conversion/EDA notebook or script to visualize class balance, sample boxes, and resolution splits.
3. Define the internal validation split and baseline training config.
4. Draft the submission builder (CSV writer + unit test on a toy example).

Once these steps are complete, we can proceed to baseline model training and iterate toward the target mAP@0.5.
