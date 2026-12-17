import os
import sys
import tempfile
import unittest
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_loader import (
    PHYSICAL_COLS,
    extract_label_from_path,
    process_single_file,
    process_partition,
)


class TestDataLoader(unittest.TestCase):
    def test_extract_label_from_path(self):
        self.assertEqual(extract_label_from_path("data/raw/Partition1/NF/B1.0@123.csv"), 0)
        self.assertEqual(extract_label_from_path("data/raw/Partition1/nf/M5.0@123.csv"), 0)
        self.assertEqual(extract_label_from_path("data/raw/Partition1/FL/M1.2@456.csv"), 1)
        self.assertEqual(extract_label_from_path("data/raw/Partition1/FL/x2.0@789.csv"), 1)
        self.assertEqual(extract_label_from_path("data/raw/Partition1/FL/C4.5@101.csv"), 0)
        self.assertEqual(extract_label_from_path("data/raw/Partition1/FL/B2.1@102.csv"), 0)

    def test_process_single_file_stats_and_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fl_dir = os.path.join(tmpdir, "FL")
            os.makedirs(fl_dir, exist_ok=True)
            fpath = os.path.join(fl_dir, "M2.5@ar100.csv")

            data = {col: [1.0, 3.0, 5.0] for col in PHYSICAL_COLS}
            data["TOTUSJH"] = [10.0, "bad_val", 20.0]
            pd.DataFrame(data).to_csv(fpath, sep="\t", index=False)

            rec = process_single_file(fpath)
            self.assertIsNotNone(rec)
            self.assertEqual(rec["file_id"], "M2.5@ar100.csv")
            self.assertEqual(rec["label"], 1)
            self.assertAlmostEqual(rec["TOTUSJH_mean"], 15.0)
            self.assertAlmostEqual(rec["TOTUSJH_min"], 10.0)
            self.assertAlmostEqual(rec["TOTUSJH_max"], 20.0)
            self.assertAlmostEqual(rec["TOTUSJH_delta"], 10.0)
            self.assertAlmostEqual(rec["USFLUX_mean"], 3.0)
            self.assertAlmostEqual(rec["USFLUX_delta"], 4.0)

    def test_process_single_file_empty_returns_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            nf_dir = os.path.join(tmpdir, "NF")
            os.makedirs(nf_dir, exist_ok=True)
            fpath = os.path.join(nf_dir, "empty.csv")
            pd.DataFrame(columns=PHYSICAL_COLS).to_csv(fpath, sep="\t", index=False)
            self.assertIsNone(process_single_file(fpath))

    def test_process_partition_writes_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fl_dir = os.path.join(tmpdir, "raw", "FL")
            nf_dir = os.path.join(tmpdir, "raw", "NF")
            os.makedirs(fl_dir, exist_ok=True)
            os.makedirs(nf_dir, exist_ok=True)

            df_pos = pd.DataFrame({col: [2.0, 4.0] for col in PHYSICAL_COLS})
            df_neg = pd.DataFrame({col: [1.0, 1.5] for col in PHYSICAL_COLS})
            df_pos.to_csv(os.path.join(fl_dir, "X1.0@1.csv"), sep="\t", index=False)
            df_neg.to_csv(os.path.join(nf_dir, "C1.0@2.csv"), sep="\t", index=False)

            out_csv = os.path.join(tmpdir, "out.csv")
            df_out = process_partition(os.path.join(tmpdir, "raw"), out_csv)
            self.assertTrue(os.path.exists(out_csv))
            self.assertEqual(len(df_out), 2)
            self.assertEqual(set(df_out["label"]), {0, 1})


if __name__ == "__main__":
    unittest.main()
