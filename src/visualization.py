"""Plotting and visual inspection helpers."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


def _finalize_figure(fig, save_path=None, show=False):
    """Save and/or display a matplotlib figure cleanly."""
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_class_distribution(df, save_path=None, show=False):
    """Plot the class frequency distribution of the dataset."""
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x="class", data=df, palette="viridis", hue="class", legend=False, ax=ax)
    ax.set_title("Dataset Distribution")
    _finalize_figure(fig, save_path, show)


def plot_training_history(history, task_name, metric="accuracy", save_path=None, show=False):
    """Plot training and validation loss and metric curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["loss"], label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title(f"{task_name} Loss")
    axes[0].legend()

    if metric in history.history:
        axes[1].plot(history.history[metric], label=f"Train {metric.capitalize()}")
        axes[1].plot(history.history[f"val_{metric}"], label=f"Val {metric.capitalize()}")
        axes[1].set_title(f"{task_name} {metric.capitalize()}")
        axes[1].legend()

    _finalize_figure(fig, save_path, show)


def compare_histories(
    hist_main,
    hist_ablation,
    task_name,
    metric,
    label_main="Main",
    label_ablation="Ablation",
    save_path=None,
    show=False,
):
    """Compare validation loss and metric curves between two training runs."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(hist_main.history["val_loss"], label=f"{label_main} Val Loss")
    axes[0].plot(hist_ablation.history["val_loss"], linestyle="--", label=f"{label_ablation} Val Loss")
    axes[0].set_title(f"{task_name}: Loss Comparison")
    axes[0].legend()

    axes[1].plot(hist_main.history[f"val_{metric}"], label=f"{label_main} Val {metric}")
    axes[1].plot(hist_ablation.history[f"val_{metric}"], linestyle="--", label=f"{label_ablation} Val {metric}")
    axes[1].set_title(f"{task_name}: {metric} Comparison")
    axes[1].legend()

    _finalize_figure(fig, save_path, show)


def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None, show=False):
    """Plot an annotated confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        confusion_matrix(y_true, y_pred),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_ylabel("True Class")
    ax.set_xlabel("Predicted Class")
    ax.set_title("Confusion Matrix (Task 1)")
    _finalize_figure(fig, save_path, show)


def visualize_classification_grid(model, generator, class_names, rows=5, cols=5, save_path=None, show=False):
    """Render a grid of Task 1 predictions with confidence scores."""
    x_batch, y_true = generator[0]
    y_pred = model.predict(x_batch, verbose=0)
    fig = plt.figure(figsize=(cols * 3, rows * 3))
    for i in range(min(rows * cols, len(x_batch))):
        ax = fig.add_subplot(rows, cols, i + 1)
        ax.imshow(x_batch[i])
        p_idx, t_idx = int(np.argmax(y_pred[i])), int(np.argmax(y_true[i]))
        color = "green" if p_idx == t_idx else "red"
        ax.set_title(
            f"T: {class_names[t_idx]}\nP: {class_names[p_idx]} ({np.max(y_pred[i]):.2f})",
            color=color,
            fontweight="bold",
        )
        ax.axis("off")
    fig.suptitle("Task 1 Results", fontsize=16)
    fig.tight_layout()
    _finalize_figure(fig, save_path, show)


def visualize_regression_grid(model, generator, class_names, rows=5, cols=5, save_path=None, show=False):
    """Render a grid of Task 2 predicted vs ground-truth object centers."""
    inputs, targets = generator[0]
    preds = model.predict(inputs, verbose=0)
    h, w = generator.target_size
    fig = plt.figure(figsize=(cols * 3, rows * 3))
    for i in range(min(rows * cols, len(targets))):
        ax = fig.add_subplot(rows, cols, i + 1)
        tx, ty = int(targets[i][0] * w), int(targets[i][1] * h)
        px, py = int(preds[i][0] * w), int(preds[i][1] * h)
        ax.imshow(inputs["img_in"][i])
        ax.scatter(tx, ty, c="red", marker="+", s=100, label="True")
        ax.scatter(px, py, c="lime", marker="x", s=100, label="Pred")
        cls_name = class_names[int(np.argmax(inputs["cls_in"][i]))]
        err = np.sqrt((tx - px) ** 2 + (ty - py) ** 2)
        ax.set_title(f"{cls_name}\nErr: {err:.1f}px", fontsize=10, fontweight="bold")
        ax.axis("off")
        if i == 0:
            ax.legend(loc="upper left")
    fig.suptitle("Task 2 Results", fontsize=16)
    fig.tight_layout()
    _finalize_figure(fig, save_path, show)


def plot_regression_error_boxplot(errors, classes, save_path=None, show=False):
    """Plot Task 2 Euclidean pixel error distribution per object class."""
    df_err = pd.DataFrame({"Class": classes, "Error (px)": errors})
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(x="Class", y="Error (px)", data=df_err, palette="Set2", hue="Class", legend=False, ax=ax)
    ax.set_title("Regression Error Distribution by Object Class")
    ax.grid(True, alpha=0.3)
    _finalize_figure(fig, save_path, show)
