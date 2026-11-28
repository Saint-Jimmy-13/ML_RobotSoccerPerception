"""Single-image inference CLI for Task 1 (classification) and Task 2 (center localization)."""

import argparse
from pathlib import Path
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical

from src.config import resolve_models_dir
from src.models import load_trained_model

DEFAULT_CLASSES = ["ball", "centerspot", "goalpost", "goalspot", "robot"]


def predict_classification(image_path, bbox, model_path, class_names=DEFAULT_CLASSES):
    """Classify the object inside a [xmin, ymin, xmax, ymax] bounding box."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape

    xmin, ymin, xmax, ymax = bbox
    xmin, ymin = max(0, int(xmin)), max(0, int(ymin))
    xmax, ymax = min(w, int(xmax)), min(h, int(ymax))
    if xmin >= xmax or ymin >= ymax:
        raise ValueError(f"Invalid or empty bounding box after clipping to image bounds ({w}x{h}): {bbox}")
    crop = img[ymin:ymax, xmin:xmax]

    x = cv2.resize(crop, (64, 64)).astype(np.float32) / 255.0
    model = load_trained_model(model_path, include_r2=False)
    probs = model.predict(np.expand_dims(x, axis=0), verbose=0)[0]
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx])


def predict_center(image_path, target_class, model_path, class_names=DEFAULT_CLASSES):
    """Predict the normalized and pixel (x, y) center of target_class in an image."""
    if target_class not in class_names:
        raise ValueError(f"Unknown class {target_class!r}. Expected one of {class_names}")

    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w, _ = img.shape

    resized = cv2.resize(img, (128, 128)).astype(np.float32) / 255.0
    cls_vec = to_categorical(class_names.index(target_class), num_classes=len(class_names)).astype(np.float32)

    model = load_trained_model(model_path, include_r2=True)
    pred = model.predict(
        {"img_in": np.expand_dims(resized, axis=0), "cls_in": np.expand_dims(cls_vec, axis=0)},
        verbose=0,
    )[0]
    nx, ny = float(pred[0]), float(pred[1])
    return (nx, ny), (nx * w, ny * h)


def parse_args():
    parser = argparse.ArgumentParser(description="Run inference on a single soccer field image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to input image.")
    parser.add_argument("--task", choices=["1", "2"], required=True, help="1=classification, 2=regression")
    parser.add_argument("--bbox", type=int, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"), help="Required for task 1.")
    parser.add_argument("--target-class", choices=DEFAULT_CLASSES, help="Required for task 2.")
    parser.add_argument("--models-dir", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    models_dir = resolve_models_dir(args.models_dir)

    if args.task == "1":
        if args.bbox is None:
            raise SystemExit("--bbox XMIN YMIN XMAX YMAX is required for --task 1")
        label, conf = predict_classification(args.image, args.bbox, models_dir / "task1_best_model.h5")
        print(f"Predicted class: {label} (confidence: {conf:.4f})")
    else:
        if args.target_class is None:
            raise SystemExit("--target-class is required for --task 2")
        (nx, ny), (px, py) = predict_center(args.image, args.target_class, models_dir / "task2_best_model.h5")
        print(f"Predicted center for '{args.target_class}': norm=({nx:.4f}, {ny:.4f}), pixels=({px:.1f}, {py:.1f})")


if __name__ == "__main__":
    main()
