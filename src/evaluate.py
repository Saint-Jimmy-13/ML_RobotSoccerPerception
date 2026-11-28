"""Evaluation CLI for saved Task 1 and Task 2 models."""

import argparse
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, r2_score

from src.config import SEED, resolve_data_dir, resolve_models_dir, set_seed
from src.data import (
    SoccerGenerator,
    filter_largest_instance,
    index_images,
    load_and_clean_data,
    split_data,
)
from src.models import load_trained_model
from src.visualization import (
    plot_confusion_matrix,
    plot_regression_error_boxplot,
    visualize_classification_grid,
    visualize_regression_grid,
)


def evaluate_task1(model_path, val_df, img_paths, class_names, batch_size=32, output_dir=None):
    """Evaluate Task 1 classification model on the validation split."""
    model = load_trained_model(model_path, include_r2=False)
    gen_val = SoccerGenerator(
        val_df, img_paths, "classification", batch_size=batch_size, target_size=(64, 64), n_classes=len(class_names), shuffle=False, augment=False
    )

    all_preds, all_labels = [], []
    for i in range(len(gen_val)):
        x_b, y_b = gen_val[i]
        preds = model.predict(x_b, verbose=0)
        all_preds.extend(np.argmax(preds, axis=1))
        all_labels.extend(np.argmax(y_b, axis=1))

    acc = accuracy_score(all_labels, all_preds)
    print(f"\n=== Task 1 Evaluation ({model_path.name}) ===")
    print(f"Validation Accuracy ({len(all_labels)} samples): {acc:.4f}")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    if output_dir is not None:
        plot_confusion_matrix(all_labels, all_preds, class_names, save_path=output_dir / "confusion_matrix.png")
        visualize_classification_grid(model, gen_val, class_names, save_path=output_dir / "task1_results.png")
    return acc


def evaluate_task2(model_path, val_df, img_paths, class_names, batch_size=32, output_dir=None, filtered=True):
    """Evaluate Task 2 regression model on the validation split."""
    model = load_trained_model(model_path, include_r2=True)
    eval_df = filter_largest_instance(val_df) if filtered else val_df
    gen_val = SoccerGenerator(
        eval_df, img_paths, "regression", batch_size=batch_size, target_size=(128, 128), n_classes=len(class_names), shuffle=False, augment=False
    )

    loss, mae, r2_batch = model.evaluate(gen_val, verbose=0)
    all_targets, all_preds, all_errs, all_classes = [], [], [], []
    h, w = gen_val.target_size
    for i in range(len(gen_val)):
        inputs, targets = gen_val[i]
        preds = model.predict(inputs, verbose=0)
        all_targets.append(targets)
        all_preds.append(preds)
        errors = np.linalg.norm((targets - preds) * [w, h], axis=1)
        all_errs.extend(errors)
        all_classes.extend([class_names[int(np.argmax(c))] for c in inputs["cls_in"]])

    y_true = np.vstack(all_targets)
    y_pred = np.vstack(all_preds)
    r2_global = r2_score(y_true, y_pred)

    print(f"\n=== Task 2 Evaluation ({model_path.name}, filtered={filtered}) ===")
    print(f"Samples: {len(eval_df)} | Loss (MSE): {loss:.4f} | MAE (norm): {mae:.4f}")
    print(f"R2 (Keras batch avg): {r2_batch:.4f} | R2 (global sklearn): {r2_global:.4f}")
    print(f"Mean Euclidean error @ 128x128: {np.mean(all_errs):.2f} px")

    if output_dir is not None:
        plot_regression_error_boxplot(all_errs, all_classes, save_path=output_dir / "task2_boxplot.png")
        visualize_regression_grid(model, gen_val, class_names, save_path=output_dir / "task2_results.png")
    return loss, mae, r2_global


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained Robot Soccer Perception models.")
    parser.add_argument("--task", choices=["1", "2", "all"], default="all")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--unfiltered-t2", action="store_true", help="Evaluate Task 2 without ambiguity filtering.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save evaluation plots.")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)

    data_dir = resolve_data_dir(args.data_dir)
    models_dir = resolve_models_dir(args.models_dir)

    img_paths = index_images(data_dir / "images")
    df_clean, class_names, _ = load_and_clean_data(data_dir / "raw" / "bbx_annotations.csv", img_paths)
    _, val_df = split_data(df_clean, seed=SEED)

    if args.task in ("1", "all"):
        evaluate_task1(models_dir / "task1_best_model.h5", val_df, img_paths, class_names, args.batch_size, args.output_dir)

    if args.task in ("2", "all"):
        evaluate_task2(
            models_dir / "task2_best_model.h5",
            val_df,
            img_paths,
            class_names,
            args.batch_size,
            args.output_dir,
            filtered=not args.unfiltered_t2,
        )


if __name__ == "__main__":
    main()
