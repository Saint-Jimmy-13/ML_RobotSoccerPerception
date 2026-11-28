# Robot Soccer Perception (SPQR Dataset)

Deep learning vision pipeline for RoboCup Standard Platform League (SPQR) robot soccer perception using TensorFlow/Keras.

This project solves two perception tasks from upper/lower robot camera images (`spqr_dataset/`):
1. **Task 1 — Object Classification**: Classify cropped bounding-box regions (`64x64`) into 5 classes: `ball`, `centerspot`, `goalpost`, `goalspot`, and `robot`.
2. **Task 2 — Object Center Localization (Regression)**: Predict normalized bounding-box center coordinates `(cx, cy) in [0, 1]^2` from the full image (`128x128`) conditioned on a one-hot target object class via a multi-input CNN.

---

## Repository Structure

```text
.
├── Dockerfile                  # TensorFlow 2.13.0 + Jupyter environment
├── build.bash                  # Build Docker image with host UID/GID mapping
├── rungpu.bash                 # Run container (auto-detects NVIDIA GPU or falls back to CPU)
├── requirements.txt            # Pinned Python dependencies
├── models/
│   ├── task1_best_model.h5     # Pre-trained Task 1 classification CNN
│   └── task2_best_model.h5     # Pre-trained Task 2 multi-input regression CNN
├── notebooks/
│   └── robot_soccer_perception.ipynb
├── report/
│   ├── report.pdf              # Full technical report & ablation analysis
│   └── img/                    # Figures generated for the report
├── spqr_dataset/
│   ├── images/                 # 2,452 JPEG camera frames
│   └── raw/
│       └── bbx_annotations.csv # 8,125 raw annotations (5,466 valid entries)
├── src/
│   ├── config.py               # Seed management and path resolution
│   ├── data.py                 # Dataset cleaning, ambiguity filtering, SoccerGenerator
│   ├── models.py               # Task 1 & Task 2 Keras architectures and r2_keras
│   ├── visualization.py        # Training curves, confusion matrix, error boxplots
│   ├── train.py                # CLI training & ablation pipeline
│   ├── evaluate.py             # CLI validation evaluation for saved models
│   └── predict.py              # CLI single-image inference
└── tests/
    └── test_pipeline.py        # Unit & integration tests
```

---

## Dataset Summary

- **Images**: 2,452 frames from upper (`640x480`) and lower (`320x240`) robot cameras.
- **Annotations**: 8,125 rows in `spqr_dataset/raw/bbx_annotations.csv`, sanitized to **5,466 valid bounding boxes** (stratified 80/20 split: 4,372 train / 1,094 validation).
- **Class imbalance**: `robot` is the majority class while `centerspot` is the rarest; handled in Task 1 using `sklearn`'s `balanced` class weights.

![Dataset Distribution](report/img/data_dist.png)

---

## Methods & Results

### Task 1: Object Classification (`64x64` crops)
- **Architecture**: 3 `Conv2D -> BatchNorm -> ReLU -> MaxPool2D` blocks (`32, 64, 128` filters) + `Dense(128)` + `Dropout(0.5)` + `Softmax(5)`.
- **Ablation (Data Augmentation)**: Random horizontal flipping improved generalization over raw training:
  - **With Augmentation (Main)**: **97.79%** validation accuracy
  - **No Augmentation (Ablation)**: **96.88%** validation accuracy

| Task 1 Accuracy | Confusion Matrix |
| :---: | :---: |
| ![Task 1 Accuracy](report/img/task1_accuracy.png) | ![Confusion Matrix](report/img/confusion_matrix.png) |

### Task 2: Center Localization (`128x128` full frame + class label)
- **Architecture**: Multi-input Y-shaped network combining a 4-block CNN (`32, 64, 128, 256` filters) on the full frame with a dense branch (`Dense(32)`) on the one-hot class vector, merged through `Dense(64)` -> `Dropout(0.2)` -> `Sigmoid(2)`.
- **Ablation (One-to-Many Ambiguity Filtering)**: Filtering to keep only the largest instance per `(filename, class)` reduced training samples by ~27% (`4,372 -> 3,174`), hurting generalization compared to training on all valid samples:
  - **Filtered Data**: `R2 = 0.4624`, `MAE = 0.1350`
  - **Unfiltered Valid Data**: `R2 = 0.5508`, `MAE = 0.1235`

| Task 2 R2 & Loss | Error Distribution by Class |
| :---: | :---: |
| ![Task 2 R2](report/img/task2_r2_keras.png) | ![Task 2 Boxplot](report/img/task2_boxplot.png) |

For full experimental details, see [report/report.pdf](report/report.pdf).

---

## Getting Started

### Option 1: Docker (Recommended)
Requires Docker (and NVIDIA Container Toolkit if using GPU; falls back to CPU automatically if no GPU is present).

```bash
# Build the image (GPU base image by default; pass a 3rd arg for CPU-only base image)
./build.bash
# CPU-only example:
# ./build.bash Dockerfile latest tensorflow/tensorflow:2.13.0-jupyter

# Start container with workspace mounted at /workspace
./rungpu.bash
```

Inside the container, Jupyter Notebook starts on port `8888`, or you can run the CLI scripts directly with `docker exec` or an interactive shell.

### Option 2: Local Python Environment (Python 3.8 - 3.11)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install tensorflow==2.13.0 -r requirements.txt
```

---

## Usage

### Evaluate Pre-trained Models
```bash
python3 -m src.evaluate --task all --output-dir outputs/
```

### Train Models (with Optional Ablations)
```bash
python3 -m src.train --task all --ablation --output-dir outputs/
# Quick 1-epoch smoke test on a subset:
python3 -m src.train --task all --smoke
```

### Single-Image Inference
```bash
# Task 1: Classify object inside bounding box [xmin ymin xmax ymax]
python3 -m src.predict --task 1 \
  --image spqr_dataset/images/upper_712209_jpg.rf.615664fc7366440b471c06efa75e8f6f.jpg \
  --bbox 199 252 289 424

# Task 2: Predict (x, y) center of a target class in an image
python3 -m src.predict --task 2 \
  --image spqr_dataset/images/upper_712209_jpg.rf.615664fc7366440b471c06efa75e8f6f.jpg \
  --target-class ball
```

### Run Tests
```bash
python3 -m unittest discover -s tests -v
```

---

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.
