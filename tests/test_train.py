import json
import os
import sys
import tempfile
import unittest
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.train import (
    load_multi_partition_splits,
    train_chronological,
    train_baseline,
)


def _make_synthetic_partition(path, n_rows, seed, offset_pos=3.0, inject_nan_val=False):
    rng = np.random.default_rng(seed)
    labels = np.zeros(n_rows, dtype=int)
    labels[: max(4, n_rows // 10)] = 1
    rng.shuffle(labels)

    f1 = rng.normal(0.0, 1.0, size=n_rows) + labels * offset_pos
    f2 = rng.normal(0.0, 1.0, size=n_rows) + labels * (offset_pos * 0.5)
    f3 = rng.uniform(0.0, 10.0, size=n_rows)

    df = pd.DataFrame({
        "file_id": [f"sample_{i}.csv" for i in range(n_rows)],
        "label": labels,
        "R_VALUE_max": f1,
        "TOTPOT_delta": f2,
        "USFLUX_mean": f3,
    })
    if inject_nan_val:
        df.loc[0, "R_VALUE_max"] = np.nan
        df.loc[1, "TOTPOT_delta"] = np.inf
    df.to_csv(path, index=False)


class TestTrainPipeline(unittest.TestCase):
    def test_train_only_imputation_no_leakage(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Train partitions P1-P3 have R_VALUE_max around 1.0, 2.0, 3.0 (median ~ 2.0)
            for p, val in ((1, 1.0), (2, 2.0), (3, 3.0)):
                pd.DataFrame({
                    "file_id": [f"p{p}_0.csv", f"p{p}_1.csv"],
                    "label": [0, 1],
                    "R_VALUE_max": [val, val],
                    "TOTPOT_delta": [10.0, 10.0],
                }).to_csv(os.path.join(tmpdir, f"partition{p}_tabular.csv"), index=False)

            # Val (P4) and Test (P5) have vastly different values + NaN/inf
            pd.DataFrame({
                "file_id": ["p4_0.csv", "p4_1.csv"],
                "label": [0, 1],
                "R_VALUE_max": [np.nan, 1000.0],
                "TOTPOT_delta": [np.inf, 9999.0],
            }).to_csv(os.path.join(tmpdir, "partition4_tabular.csv"), index=False)

            pd.DataFrame({
                "file_id": ["p5_0.csv", "p5_1.csv"],
                "label": [0, 1],
                "R_VALUE_max": [np.nan, 5000.0],
                "TOTPOT_delta": [-np.inf, 8888.0],
            }).to_csv(os.path.join(tmpdir, "partition5_tabular.csv"), index=False)

            X_tr, _, X_val, _, X_test, _, cols, medians = load_multi_partition_splits(data_dir=tmpdir)
            self.assertEqual(cols, ["R_VALUE_max", "TOTPOT_delta"])
            self.assertAlmostEqual(medians["R_VALUE_max"], 2.0)
            self.assertAlmostEqual(medians["TOTPOT_delta"], 10.0)
            # Val/Test NaNs & infs must receive train medians, NOT 1000/5000
            self.assertAlmostEqual(X_val.loc[0, "R_VALUE_max"], 2.0)
            self.assertAlmostEqual(X_val.loc[0, "TOTPOT_delta"], 10.0)
            self.assertAlmostEqual(X_test.loc[0, "R_VALUE_max"], 2.0)
            self.assertAlmostEqual(X_test.loc[0, "TOTPOT_delta"], 10.0)
            self.assertEqual(len(X_tr), 6)

    def test_schema_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for p in (1, 2, 3, 4):
                pd.DataFrame({
                    "file_id": ["a.csv"],
                    "label": [0],
                    "feat_a": [1.0],
                }).to_csv(os.path.join(tmpdir, f"partition{p}_tabular.csv"), index=False)

            pd.DataFrame({
                "file_id": ["b.csv"],
                "label": [0],
                "feat_different": [1.0],
            }).to_csv(os.path.join(tmpdir, "partition5_tabular.csv"), index=False)

            with self.assertRaises(ValueError):
                load_multi_partition_splits(data_dir=tmpdir)

    def test_train_chronological_and_benchmark_output(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = os.path.join(tmpdir, "processed")
            model_dir = os.path.join(tmpdir, "models")
            os.makedirs(data_dir, exist_ok=True)

            for p in range(1, 6):
                _make_synthetic_partition(
                    os.path.join(data_dir, f"partition{p}_tabular.csv"),
                    n_rows=60,
                    seed=100 + p,
                    inject_nan_val=(p in (2, 4, 5)),
                )

            results, report_path = train_chronological(
                data_dir=data_dir,
                model_type="all",
                calibrate="sigmoid",
                output_model_dir=model_dir,
            )

            self.assertEqual(len(results), 4)
            self.assertTrue(os.path.exists(report_path))

            with open(report_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(len(saved), 4)

            bundle = joblib.load(os.path.join(model_dir, "lightgbm_baseline.joblib"))
            for key in ("model", "threshold", "features", "train_medians", "train_metrics", "val_metrics", "test_metrics"):
                self.assertIn(key, bundle)
            self.assertTrue(bundle["calibrated"] == "sigmoid")
            self.assertGreater(bundle["test_metrics"]["tss"], 0.4)

    def test_single_file_train_baseline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = os.path.join(tmpdir, "p1.csv")
            model_dir = os.path.join(tmpdir, "models")
            _make_synthetic_partition(csv_path, n_rows=80, seed=42, inject_nan_val=True)

            _, metrics = train_baseline(
                data_path=csv_path,
                model_type="lightgbm",
                output_model_dir=model_dir,
            )
            self.assertIn("tss", metrics)
            self.assertTrue(os.path.exists(os.path.join(model_dir, "lightgbm_baseline.joblib")))


if __name__ == "__main__":
    unittest.main()
