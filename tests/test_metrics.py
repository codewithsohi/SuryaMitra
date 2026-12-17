import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.metrics import (
    compute_contingency_table,
    true_skill_statistic,
    heidke_skill_score,
    evaluate_forecast,
    find_optimal_threshold,
)


class TestMetrics(unittest.TestCase):
    def test_contingency_and_skill_scores(self):
        y_true = [1, 0, 1, 0, 0, 0, 1, 0]
        y_pred = [1, 0, 0, 0, 0, 0, 1, 0]
        tp, fp, fn, tn = compute_contingency_table(y_true, y_pred)
        self.assertEqual((tp, fp, fn, tn), (2, 0, 1, 5))

        tss = true_skill_statistic(y_true, y_pred)
        # TPR = 2/3, FPR = 0/5 -> TSS = 2/3
        self.assertAlmostEqual(tss, 2 / 3, places=4)

        hss = heidke_skill_score(y_true, y_pred)
        self.assertGreater(hss, 0.0)

    def test_evaluate_forecast_and_threshold_sweep(self):
        y_true = [1, 0, 1, 0, 0, 0, 1, 0]
        y_prob = [0.9, 0.1, 0.4, 0.2, 0.05, 0.15, 0.85, 0.3]

        eval_res = evaluate_forecast(y_true, y_prob, threshold=0.5)
        for key in ("tss", "hss", "brier_score", "pr_auc", "roc_auc", "recall", "precision", "fpr"):
            self.assertIn(key, eval_res)

        best_tau_tss, best_tss, history_tss = find_optimal_threshold(y_true, y_prob, metric="tss")
        self.assertTrue(0.0 < best_tau_tss < 1.0)
        self.assertGreater(best_tss, 0.0)
        self.assertEqual(len(history_tss), 100)

        best_tau_hss, best_hss, _ = find_optimal_threshold(y_true, y_prob, metric="hss")
        self.assertTrue(0.0 < best_tau_hss < 1.0)
        self.assertGreater(best_hss, 0.0)

    def test_edge_cases(self):
        # Single-class ground truth should not raise
        res = evaluate_forecast([0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4], threshold=0.5)
        self.assertEqual(res["tss"], 0.0)
        self.assertEqual(res["roc_auc"], 0.5)

        # Invalid metric name
        with self.assertRaises(ValueError):
            find_optimal_threshold([0, 1], [0.2, 0.8], metric="invalid")


if __name__ == "__main__":
    unittest.main()
