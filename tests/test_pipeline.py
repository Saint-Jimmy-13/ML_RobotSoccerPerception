"""Unit and integration tests for the Robot Soccer Perception pipeline."""

import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, resolve_data_dir, resolve_models_dir
from src.data import (
    SoccerGenerator,
    filter_largest_instance,
    index_images,
    load_and_clean_data,
    split_data,
)
from src.models import (
    build_classification_model,
    build_regression_model,
    load_trained_model,
    r2_keras,
)
from src.predict import predict_classification


class TestDataPipeline(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.img_dir = Path(self.tmpdir.name) / "images"
        self.img_dir.mkdir(parents=True)

        # Create a 100x80 dummy RGB image
        dummy = np.zeros((80, 100, 3), dtype=np.uint8)
        dummy[10:30, 20:60] = (0, 255, 0)
        self.img_path = self.img_dir / "sample1.jpg"
        cv2.imwrite(str(self.img_path), dummy)

        self.csv_path = Path(self.tmpdir.name) / "annotations.csv"
        df = pd.DataFrame(
            [
                {"filename": "sample1.jpg", "width": 100, "height": 80, "class": "robot", "xmin": 10, "ymin": 10, "xmax": 30, "ymax": 30},
                {"filename": "sample1.jpg", "width": 100, "height": 80, "class": "robot", "xmin": 10, "ymin": 10, "xmax": 70, "ymax": 60},
                {"filename": "sample1.jpg", "width": 100, "height": 80, "class": "ball", "xmin": 40, "ymin": 20, "xmax": 60, "ymax": 40},
                {"filename": "missing.jpg", "width": 100, "height": 80, "class": "ball", "xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10},
            ]
        )
        df.to_csv(self.csv_path, index=False)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_index_and_clean_and_filter(self):
        img_paths = index_images(self.img_dir)
        self.assertEqual(list(img_paths.keys()), ["sample1.jpg"])

        df_clean, class_names, class_map = load_and_clean_data(self.csv_path, img_paths)
        self.assertEqual(len(df_clean), 3)
        self.assertEqual(class_names, ["ball", "robot"])
        self.assertEqual(class_map, {"ball": 0, "robot": 1})

        df_filtered = filter_largest_instance(df_clean)
        self.assertEqual(len(df_filtered), 2)
        robot_row = df_filtered[df_filtered["class"] == "robot"].iloc[0]
        self.assertEqual(robot_row["xmax"], 70)

    def test_generator_batches_and_flip_math(self):
        img_paths = index_images(self.img_dir)
        df_clean, class_names, _ = load_and_clean_data(self.csv_path, img_paths)

        gen_clf = SoccerGenerator(
            df_clean, img_paths, task_type="classification", batch_size=2, target_size=(64, 64), n_classes=len(class_names), shuffle=False
        )
        self.assertEqual(len(gen_clf), 2)
        x0, y0 = gen_clf[0]
        x1, y1 = gen_clf[1]
        self.assertEqual(x0.shape, (2, 64, 64, 3))
        self.assertEqual(y0.shape, (2, 2))
        self.assertEqual(x1.shape, (1, 64, 64, 3))
        self.assertEqual(y1.shape, (1, 2))

        gen_reg = SoccerGenerator(
            df_clean, img_paths, task_type="regression", batch_size=3, target_size=(128, 128), n_classes=len(class_names), shuffle=False, augment=False
        )
        inputs, targets = gen_reg[0]
        self.assertEqual(inputs["img_in"].shape, (3, 128, 128, 3))
        self.assertEqual(inputs["cls_in"].shape, (3, 2))
        self.assertEqual(targets.shape, (3, 2))
        # Row 0 center: x=(10+30)/2/100=0.2, y=(10+30)/2/80=0.25
        self.assertAlmostEqual(float(targets[0, 0]), 0.2, places=5)
        self.assertAlmostEqual(float(targets[0, 1]), 0.25, places=5)

    def test_validation_guards_and_nonsquare_resize(self):
        with self.assertRaises(ValueError):
            load_and_clean_data(self.csv_path, {})

        img_paths = index_images(self.img_dir)
        df_clean, class_names, _ = load_and_clean_data(self.csv_path, img_paths)
        gen_rect = SoccerGenerator(
            df_clean, img_paths, task_type="classification", batch_size=2, target_size=(48, 80), n_classes=len(class_names), shuffle=False
        )
        x_rect, _ = gen_rect[0]
        self.assertEqual(x_rect.shape, (2, 48, 80, 3))

        model_path = resolve_models_dir() / "task1_best_model.h5"
        with self.assertRaises(ValueError):
            predict_classification(self.img_path, [80, 20, 40, 60], model_path)


class TestModelsAndRepoAssets(unittest.TestCase):
    def test_model_builders_and_r2(self):
        clf = build_classification_model((64, 64, 3), 5)
        self.assertEqual(clf.output_shape, (None, 5))

        reg = build_regression_model((128, 128, 3), 5)
        self.assertEqual(reg.output_shape, (None, 2))

        y_true = np.array([[0.2, 0.4], [0.8, 0.6]], dtype=np.float32)
        self.assertAlmostEqual(float(r2_keras(y_true, y_true).numpy()), 1.0, places=5)

    def test_dataset_and_saved_models_load(self):
        data_dir = resolve_data_dir()
        models_dir = resolve_models_dir()
        self.assertTrue((data_dir / "raw" / "bbx_annotations.csv").exists())
        self.assertTrue((models_dir / "task1_best_model.h5").exists())
        self.assertTrue((models_dir / "task2_best_model.h5").exists())

        img_paths = index_images(data_dir / "images")
        self.assertEqual(len(img_paths), 2452)
        df_clean, class_names, _ = load_and_clean_data(data_dir / "raw" / "bbx_annotations.csv", img_paths)
        self.assertEqual(len(df_clean), 5466)
        self.assertEqual(class_names, ["ball", "centerspot", "goalpost", "goalspot", "robot"])

        train_df, val_df = split_data(df_clean)
        self.assertEqual(len(train_df), 4372)
        self.assertEqual(len(val_df), 1094)

        m1 = load_trained_model(models_dir / "task1_best_model.h5", include_r2=False)
        m2 = load_trained_model(models_dir / "task2_best_model.h5", include_r2=True)
        self.assertEqual(m1.output_shape, (None, 5))
        self.assertEqual(m2.output_shape, (None, 2))


if __name__ == "__main__":
    unittest.main()
