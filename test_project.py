"""Smoke checks for the published results and Streamlit demo."""
import json
import unittest

import joblib
import numpy as np
import torch
from streamlit.testing.v1 import AppTest

from har import ACTIVITIES, RESULTS, ROOT, summary_features
from model import ActivityCNN


class ProjectSmokeTest(unittest.TestCase):
    def test_report_splits_and_counts(self):
        report = json.loads((RESULTS / "metrics.json").read_text(encoding="utf-8"))
        split = report["split"]
        train = set(split["train_subjects"])
        validation = set(split["validation_subjects"])
        test = set(split["test_subjects"])
        self.assertEqual(len(train | validation | test), 30)
        self.assertFalse(train & validation or train & test or validation & test)
        for model in report["models"].values():
            matrix = np.array(model["confusion_matrix"])
            self.assertEqual(matrix.shape, (6, 6))
            self.assertEqual(matrix.sum(), split["test_windows"])
            self.assertAlmostEqual(matrix.trace() / matrix.sum(), model["accuracy"])
            per_class = 2 * matrix.diagonal() / (matrix.sum(axis=0) + matrix.sum(axis=1))
            self.assertAlmostEqual(per_class.mean(), model["macro_f1"])

    def test_saved_models_match_demo_predictions(self):
        forest = joblib.load(RESULTS / "forest.joblib")
        cnn = ActivityCNN()
        cnn.load_state_dict(torch.load(RESULTS / "cnn.pt", map_location="cpu", weights_only=True))
        cnn.eval()
        with np.load(RESULTS / "demo.npz") as data, torch.inference_mode():
            windows = data["signals"]
            self.assertEqual(set(data["actual"]), set(range(len(ACTIVITIES))))
            np.testing.assert_array_equal(forest.predict(summary_features(windows)), data["forest"])
            predicted = cnn(torch.from_numpy((windows - data["mean"]) / data["std"]))
            np.testing.assert_array_equal(predicted.argmax(dim=1).numpy(), data["cnn"])

    def test_demo_selectors(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.title[0].value, "Phone Activity Recognition")
        app.selectbox[0].select("Standing").run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.table), 2)


if __name__ == "__main__":
    unittest.main()
