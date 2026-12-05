"""Supplement calibration 2x2 post-processing tests (numpy only, no torch)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "supplement"))

from calibration_2x2 import (  # noqa: E402
    experiment_a_row,
    in_sample_crosscheck,
    paper_cell_row,
)
from common_sup import binary_auroc, rates_at_threshold  # noqa: E402
from coral_oof import (  # noqa: E402  (numpy-only paths)
    experiment_b_row,
    folds_match_summary,
    validate_oof_against_summary,
)


def fake_summary(in_sample_scores, oof_scores):
    return {
        "score_calibration": {
            "in_sample_reference_scores": {
                "coral": {"maximum": float(np.max(in_sample_scores)), "median": float(np.median(in_sample_scores))}
            },
            "out_of_fold_reference_scores": {
                "coral": {"maximum": float(np.max(oof_scores)), "median": float(np.median(oof_scores))}
            },
            "calibrators": {
                "coral": {
                    "sample_count": len(oof_scores),
                    "common_threshold": float(np.nextafter(-np.log(0.05), -np.inf)),
                    "raw_score_max": float(np.max(oof_scores)),
                    "raw_score_median": float(np.median(oof_scores)),
                }
            },
        }
    }


class MetricsTest(unittest.TestCase):
    def test_auroc_perfect_and_ties(self):
        self.assertEqual(binary_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(binary_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9][::-1]), 0.0)
        self.assertEqual(binary_auroc([0, 1], [0.5, 0.5]), 0.5)
        self.assertAlmostEqual(binary_auroc([0, 0, 1, 1, 1], [1.0, 2.0, 3.0, 4.0, 5.0]), 1.0)

    def test_rates_strict_threshold(self):
        fpr, tpr = rates_at_threshold([0, 0, 0, 0, 1, 1], [1, 2, 3, 4, 5, 6], 4.0)
        self.assertEqual(fpr, 0.0)
        self.assertEqual(tpr, 1.0)
        fpr, tpr = rates_at_threshold([0, 0, 0, 0, 1, 1], [1, 2, 3, 4, 5, 6], 5.0)
        self.assertEqual(fpr, 0.0)
        self.assertEqual(tpr, 0.5)


class ExperimentATest(unittest.TestCase):
    def test_threshold_is_in_sample_maximum(self):
        in_sample = [0.1, 0.2, 0.3, 0.5]
        oof = [0.2, 0.4, 0.6, 0.8]
        summary = fake_summary(in_sample, oof)
        predictions = [
            {"label": 0, "coral_score": 0.45, "coral_score_calibrated": 1.0},
            {"label": 0, "coral_score": 0.6, "coral_score_calibrated": 4.0},
            {"label": 1, "coral_score": 0.55, "coral_score_calibrated": 3.5},
            {"label": 1, "coral_score": 0.2, "coral_score_calibrated": 0.1},
        ]
        row = experiment_a_row(summary, predictions)
        self.assertEqual(row["threshold"], 0.5)  # max(in-sample)
        # strict > 0.5: normal 0.6 -> FPR 1/2; anomaly 0.55 -> TPR 1/2
        self.assertEqual(row["normal_fpr"], 0.5)
        self.assertEqual(row["anomaly_tpr"], 0.5)
        paper = paper_cell_row(summary, predictions)
        # calibrated scores > nextafter(-log .05)=2.9957: normal 4.0 -> FPR 1/2, anomaly 3.5 -> TPR 1/2
        self.assertEqual(paper["normal_fpr"], 0.5)
        self.assertEqual(paper["anomaly_tpr"], 0.5)

    def test_in_sample_crosscheck_flags_consistency(self):
        oof = [0.2, 0.4, 0.6, 0.8]
        summary = fake_summary([0.1, 0.3], oof)
        check = in_sample_crosscheck(summary)
        self.assertTrue(check["consistency_oof_max_equals_calibrator_raw_max"])
        summary["score_calibration"]["calibrators"]["coral"]["raw_score_max"] = 0.7
        check = in_sample_crosscheck(summary)
        self.assertFalse(check["consistency_oof_max_equals_calibrator_raw_max"])


class ExperimentBTest(unittest.TestCase):
    def test_quantile_threshold_linear(self):
        oof = np.arange(20, dtype=np.float64)  # 0..19; quantile(.95, linear) = 18.05
        predictions = [
            {"label": 0, "coral_score": 18.0},
            {"label": 0, "coral_score": 18.1},
            {"label": 1, "coral_score": 19.0},
            {"label": 1, "coral_score": 5.0},
        ]
        row = experiment_b_row(oof.tolist(), predictions)
        self.assertAlmostEqual(row["threshold"], float(np.quantile(oof, 0.95, method="linear")))
        self.assertEqual(row["normal_fpr"], 0.5)
        self.assertEqual(row["anomaly_tpr"], 0.5)
        self.assertEqual(row["calibration_samples"], 20)

    def test_validate_oof_against_summary(self):
        rng = np.random.default_rng(3)
        oof = rng.normal(size=20).tolist()
        in_sample = rng.normal(size=20).tolist()
        summary = fake_summary(in_sample, oof)
        check = validate_oof_against_summary(oof, in_sample, summary)
        self.assertTrue(check["oof_max_match"])
        self.assertTrue(check["oof_median_match"])
        self.assertTrue(check["in_sample_max_match"])
        check = validate_oof_against_summary([v + 0.1 for v in oof], in_sample, summary)
        self.assertFalse(check["oof_max_match"])

    def test_folds_match_summary(self):
        def crossfit_folds_numpy(sample_count, fold_count, seed):
            order = np.random.default_rng(seed).permutation(sample_count).tolist()
            held_groups = [order[index::fold_count] for index in range(fold_count)]
            all_indices = set(range(sample_count))
            return [
                (sorted(all_indices.difference(set(held))), sorted(held)) for held in held_groups
            ]

        folds = crossfit_folds_numpy(20, 5, seed=11)
        base_ids = [f"id_{i}" for i in range(20)]
        summary_folds = [
            {
                "fit_base_ids": [base_ids[i] for i in fit],
                "held_out_base_ids": [base_ids[i] for i in held],
            }
            for fit, held in folds
        ]
        summary = {"score_calibration": {"folds": summary_folds}}
        self.assertTrue(folds_match_summary(folds, base_ids, summary))
        shuffled = list(reversed(summary_folds))
        self.assertFalse(folds_match_summary(folds, base_ids, {"score_calibration": {"folds": shuffled}}))


if __name__ == "__main__":
    unittest.main()
