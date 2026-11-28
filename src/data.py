"""Dataset indexing, cleaning, splitting, and Keras Sequence generator."""

import math
import os
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import Sequence, to_categorical

from src.config import SEED


def index_images(image_dir):
    """Build a {filename: full_path} lookup dictionary for all images under image_dir."""
    paths = {}
    for root, _, files in os.walk(image_dir):
        for fname in files:
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                paths[fname] = os.path.join(root, fname)
    return paths


def load_and_clean_data(csv_path, img_paths):
    """Load bounding box annotations and discard entries missing image files."""
    df = pd.read_csv(csv_path, sep=",", header=0)
    df_clean = df[df["filename"].isin(img_paths)].reset_index(drop=True)
    if df_clean.empty:
        raise ValueError(f"No annotations in {csv_path} matched indexed images.")

    class_names = sorted(df_clean["class"].unique())
    class_map = {name: idx for idx, name in enumerate(class_names)}
    df_clean["class_id"] = df_clean["class"].map(class_map)
    return df_clean, class_names, class_map


def filter_largest_instance(df):
    """Keep only the largest bounding box per (filename, class) pair to resolve one-to-many ambiguity."""
    df = df.copy()
    df["area"] = (df["xmax"] - df["xmin"]) * (df["ymax"] - df["ymin"])
    df_sorted = df.sort_values("area", ascending=False)
    df_unique = df_sorted.drop_duplicates(subset=["filename", "class"])
    return df_unique.drop(columns=["area"]).reset_index(drop=True)


def split_data(df_clean, test_size=0.2, seed=SEED):
    """Perform a stratified train/validation split."""
    return train_test_split(
        df_clean,
        test_size=test_size,
        random_state=seed,
        stratify=df_clean["class"],
    )


class SoccerGenerator(Sequence):
    """On-the-fly Keras Sequence generator for Task 1 (classification) and Task 2 (regression)."""

    def __init__(
        self,
        df,
        img_path_dict,
        task_type="classification",
        batch_size=32,
        target_size=(64, 64),
        n_classes=None,
        shuffle=True,
        augment=False,
    ):
        if task_type not in ("classification", "regression"):
            raise ValueError(f"Unsupported task_type: {task_type!r}")
        self.df = df.reset_index(drop=True)
        self.img_path_dict = img_path_dict
        self.task_type = task_type
        self.batch_size = batch_size
        self.target_size = target_size
        self.n_classes = n_classes if n_classes is not None else int(df["class"].nunique())
        self.shuffle = shuffle
        self.augment = augment
        self.indices = np.arange(len(self.df))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(math.ceil(len(self.df) / self.batch_size))

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def _load_rgb(self, filename):
        img = cv2.imread(self.img_path_dict[filename])
        if img is None:
            raise FileNotFoundError(f"Unable to read image: {self.img_path_dict.get(filename)}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, index):
        batch_indices = self.indices[index * self.batch_size : (index + 1) * self.batch_size]
        batch_df = self.df.iloc[batch_indices]
        n = len(batch_df)

        x_img = np.empty((n, *self.target_size, 3), dtype=np.float32)
        resize_wh = (self.target_size[1], self.target_size[0])

        if self.task_type == "classification":
            y = np.empty(n, dtype=int)
        else:
            x_cls = np.empty((n, self.n_classes), dtype=np.float32)
            y = np.empty((n, 2), dtype=np.float32)

        for i, (_, row) in enumerate(batch_df.iterrows()):
            img = self._load_rgb(row["filename"])
            h, w, _ = img.shape
            flip = self.augment and np.random.rand() > 0.5

            if self.task_type == "classification":
                xmin, ymin = max(0, int(row["xmin"])), max(0, int(row["ymin"]))
                xmax, ymax = min(w, int(row["xmax"])), min(h, int(row["ymax"]))
                crop = img[ymin:ymax, xmin:xmax]
                if crop.size == 0:
                    crop = img
                crop = cv2.resize(crop, resize_wh)
                if flip:
                    crop = cv2.flip(crop, 1)
                x_img[i] = crop / 255.0
                y[i] = row["class_id"]
            else:
                resized = cv2.resize(img, resize_wh)
                if flip:
                    resized = cv2.flip(resized, 1)
                x_img[i] = resized / 255.0
                x_cls[i] = to_categorical(row["class_id"], num_classes=self.n_classes)

                center_x = (row["xmin"] + row["xmax"]) / 2.0 / w
                center_y = (row["ymin"] + row["ymax"]) / 2.0 / h
                if flip:
                    center_x = 1.0 - center_x
                y[i, 0] = center_x
                y[i, 1] = center_y

        if self.task_type == "classification":
            return x_img, to_categorical(y, num_classes=self.n_classes)
        return {"img_in": x_img, "cls_in": x_cls}, y
