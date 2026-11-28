"""Training CLI for Task 1 (classification), Task 2 (regression), and ablation studies."""

import argparse
from pathlib import Path
import numpy as np
from sklearn.utils import class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from src.config import SEED, resolve_data_dir, resolve_models_dir, set_seed
from src.data import (
    SoccerGenerator,
    filter_largest_instance,
    index_images,
    load_and_clean_data,
    split_data,
)
from src.models import build_classification_model, build_regression_model
from src.visualization import compare_histories, plot_training_history


def _train_task1(train_df, val_df, img_paths, class_names, models_dir, output_dir, epochs, batch_size, run_ablation):
    """Train Task 1 classification model and optional no-augmentation ablation."""
    n_classes = len(class_names)
    gen_train = SoccerGenerator(
        train_df, img_paths, "classification", batch_size=batch_size, target_size=(64, 64), n_classes=n_classes, shuffle=True, augment=True
    )
    gen_val = SoccerGenerator(
        val_df, img_paths, "classification", batch_size=batch_size, target_size=(64, 64), n_classes=n_classes, shuffle=False, augment=False
    )

    weights = class_weight.compute_class_weight(
        "balanced", classes=np.unique(train_df["class_id"]), y=train_df["class_id"]
    )
    cw_dict = dict(enumerate(weights))

    model = build_classification_model((64, 64, 3), n_classes)
    ckpt_path = models_dir / "task1_best_model.h5"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(
        gen_train,
        validation_data=gen_val,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=cw_dict,
        verbose=1,
    )
    acc_main = float(model.evaluate(gen_val, verbose=0)[1])

    if output_dir is not None:
        plot_training_history(history, "Task 1", "accuracy", save_path=output_dir / "task1_accuracy.png")

    acc_ablation = None
    if run_ablation:
        gen_abl = SoccerGenerator(
            train_df, img_paths, "classification", batch_size=batch_size, target_size=(64, 64), n_classes=n_classes, shuffle=True, augment=False
        )
        model_abl = build_classification_model((64, 64, 3), n_classes)
        hist_abl = model_abl.fit(
            gen_abl,
            validation_data=gen_val,
            epochs=epochs,
            callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
            class_weight=cw_dict,
            verbose=1,
        )
        acc_ablation = float(model_abl.evaluate(gen_val, verbose=0)[1])
        if output_dir is not None:
            compare_histories(
                history, hist_abl, "Task 1", "accuracy", "With Aug", "No Aug", save_path=output_dir / "task1_ablation.png"
            )

    return acc_main, acc_ablation


def _train_task2(train_df, val_df, img_paths, class_names, models_dir, output_dir, epochs, batch_size, run_ablation):
    """Train Task 2 multi-input regression model and optional unfiltered ablation."""
    n_classes = len(class_names)
    train_reg = filter_largest_instance(train_df)
    val_reg = filter_largest_instance(val_df)

    gen_train = SoccerGenerator(
        train_reg, img_paths, "regression", batch_size=batch_size, target_size=(128, 128), n_classes=n_classes, shuffle=True, augment=True
    )
    gen_val = SoccerGenerator(
        val_reg, img_paths, "regression", batch_size=batch_size, target_size=(128, 128), n_classes=n_classes, shuffle=False, augment=False
    )

    model = build_regression_model((128, 128, 3), n_classes)
    ckpt_path = models_dir / "task2_best_model.h5"
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
        ModelCheckpoint(str(ckpt_path), monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(gen_train, validation_data=gen_val, epochs=epochs, callbacks=callbacks, verbose=1)
    res_main = model.evaluate(gen_val, verbose=0)

    if output_dir is not None:
        plot_training_history(history, "Task 2", "r2_keras", save_path=output_dir / "task2_r2_keras.png")

    res_ablation = None
    if run_ablation:
        gen_abl = SoccerGenerator(
            train_df, img_paths, "regression", batch_size=batch_size, target_size=(128, 128), n_classes=n_classes, shuffle=True, augment=True
        )
        gen_val_abl = SoccerGenerator(
            val_df, img_paths, "regression", batch_size=batch_size, target_size=(128, 128), n_classes=n_classes, shuffle=False, augment=False
        )
        model_abl = build_regression_model((128, 128, 3), n_classes)
        hist_abl = model_abl.fit(
            gen_abl,
            validation_data=gen_val_abl,
            epochs=epochs,
            callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
            verbose=1,
        )
        res_ablation = model_abl.evaluate(gen_val_abl, verbose=0)
        if output_dir is not None:
            compare_histories(
                history, hist_abl, "Task 2", "r2_keras", "With Filter", "No Filter (Raw)", save_path=output_dir / "task2_ablation.png"
            )

    return res_main, res_ablation


def parse_args():
    parser = argparse.ArgumentParser(description="Train Robot Soccer Perception models.")
    parser.add_argument("--task", choices=["1", "2", "all"], default="all")
    parser.add_argument("--epochs-t1", type=int, default=30)
    parser.add_argument("--epochs-t2", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ablation", action="store_true", help="Also run ablation studies.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save training curves.")
    parser.add_argument("--smoke", action="store_true", help="Run 1-epoch smoke test on a small subset.")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(SEED)

    data_dir = resolve_data_dir(args.data_dir)
    models_dir = resolve_models_dir(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    img_paths = index_images(data_dir / "images")
    df_clean, class_names, _ = load_and_clean_data(data_dir / "raw" / "bbx_annotations.csv", img_paths)
    train_df, val_df = split_data(df_clean, seed=SEED)

    if args.smoke:
        train_df = train_df.head(64).reset_index(drop=True)
        val_df = val_df.head(32).reset_index(drop=True)
        args.epochs_t1 = 1
        args.epochs_t2 = 1

    print(f"Indexed {len(img_paths)} images | Clean samples: {len(df_clean)} | Train: {len(train_df)} | Val: {len(val_df)}")

    if args.task in ("1", "all"):
        acc_main, acc_abl = _train_task1(
            train_df, val_df, img_paths, class_names, models_dir, args.output_dir, args.epochs_t1, args.batch_size, args.ablation
        )
        print(f"Task 1 Main Val Accuracy: {acc_main:.4f}")
        if acc_abl is not None:
            print(f"Task 1 Ablation (No Aug) Val Accuracy: {acc_abl:.4f}")

    if args.task in ("2", "all"):
        res_main, res_abl = _train_task2(
            train_df, val_df, img_paths, class_names, models_dir, args.output_dir, args.epochs_t2, args.batch_size, args.ablation
        )
        print(f"Task 2 Main Val Loss: {res_main[0]:.4f} | MAE: {res_main[1]:.4f} | R2: {res_main[2]:.4f}")
        if res_abl is not None:
            print(f"Task 2 Ablation (Raw) Val Loss: {res_abl[0]:.4f} | MAE: {res_abl[1]:.4f} | R2: {res_abl[2]:.4f}")


if __name__ == "__main__":
    main()
