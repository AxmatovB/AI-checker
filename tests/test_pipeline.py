"""Kichik sun'iy ma'lumotda tezkor tekshiruvlar (haqiqiy dataset kerak emas).

Ishga tushirish:  python -m unittest discover -s tests -v
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detector.core import (
    REQUIRED_COLUMNS, split_and_scale, get_model, load_csv,
)


def make_fake_df(n=3000, fraud_rate=0.03, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    data = {"Time": np.sort(rng.uniform(0, 172800, n))}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0, 1, n) + (y * 2.5 if i in (4, 11, 14) else 0)
    data["Amount"] = rng.exponential(80, n)
    data["Class"] = y
    return pd.DataFrame(data)[REQUIRED_COLUMNS]


class TestCore(unittest.TestCase):
    def test_scaler_fit_only_on_train(self):
        df = make_fake_df()
        X_tr, X_te, y_tr, y_te, scalers = split_and_scale(df, test_size=0.25)
        raw_train = df.loc[X_tr.index, "Amount"]
        self.assertAlmostEqual(scalers["Amount"].mean_[0], raw_train.mean(), places=6)
        self.assertAlmostEqual(X_tr["Amount"].mean(), 0.0, places=6)
        # stratify: fraud ulushi taxminan bir xil
        self.assertAlmostEqual(y_tr.mean(), y_te.mean(), delta=0.01)

    def test_no_double_weighting_after_smote(self):
        balanced = np.array([0] * 100 + [1] * 100)
        imbalanced = np.array([0] * 990 + [1] * 10)
        self.assertIsNone(get_model("Random Forest", balanced).class_weight)
        self.assertEqual(get_model("Random Forest", imbalanced).class_weight, "balanced")
        self.assertEqual(get_model("XGBoost", balanced).get_params()["scale_pos_weight"], 1.0)
        self.assertAlmostEqual(get_model("XGBoost", imbalanced).get_params()["scale_pos_weight"], 99.0)

    def test_load_csv_rejects_wrong_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.csv"
            pd.DataFrame({"a": [1]}).to_csv(p, index=False)
            with self.assertRaises(ValueError):
                load_csv(p)

    def test_headless_run_end_to_end(self):
        from fraud_detector.cli import run_analysis
        from fraud_detector.plots import PLOT_FILES
        with tempfile.TemporaryDirectory() as d:
            csv = Path(d) / "fake.csv"
            make_fake_df().to_csv(csv, index=False)
            out = Path(d) / "out"
            res = run_analysis(csv, out_dir=out, echo=lambda *a: None)
            self.assertEqual(len(res.all_metrics), 5)
            for m in res.all_metrics.values():
                self.assertGreater(m["roc_auc"], 0.8)
            for name in PLOT_FILES:
                self.assertTrue((out / name).exists(), name)
            self.assertTrue((out / "natijalar_xulosa.txt").exists())
            self.assertTrue((out / "metrics.json").exists())


if __name__ == "__main__":
    unittest.main()
