"""Experiment B / 16-20 diagnosis torch tests (synthetic tensors, no data needed)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "supplement"))

from coral_oof import (  # noqa: E402
    compute_oof_and_insample,
    experiment_b_row,
    validate_oof_against_summary,
)


def score_fn_factory(offset: float = 0.0):
    def score_fn(features: torch.Tensor) -> list[float]:
        return [float(value) + offset for value in features.mean(dim=(1, 2, 3)).cpu()]

    return score_fn


class ComputeOofTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.source = torch.randn(8, 16, 4, 4)
        self.reference = torch.randn(20, 16, 4, 4) + 1.5
        from msdflow.score_calibration import crossfit_folds

        self.folds = crossfit_folds(20, 5, seed=7)
        self.coral_kwargs = dict(coral_shrinkage=0.1, coral_max_patches=2000, patch_seed=11)

    def test_oof_covers_each_sample_once(self):
        oof, in_sample, folds_records = compute_oof_and_insample(
            self.source, self.reference, self.folds, score_fn=score_fn_factory(), **self.coral_kwargs
        )
        self.assertEqual(oof.shape, (20,))
        self.assertTrue(np.isfinite(oof).all())
        self.assertEqual(in_sample.shape, (20,))
        self.assertEqual(len(folds_records), 5)
        held_all = sorted(index for record in folds_records for index in record["held_out_indices"])
        self.assertEqual(held_all, list(range(20)))
        # 折记录中的分数与 oof 向量按索引一一对应（映射正确性）；
        # 数值不与原始特征均比对——score_fn 作用在 CORAL 对齐后的特征上。
        for record in folds_records:
            for local_index, global_index in enumerate(record["held_out_indices"]):
                self.assertAlmostEqual(oof[global_index], record["held_out_scores"][local_index], places=8)

    def test_determinism(self):
        first = compute_oof_and_insample(
            self.source, self.reference, self.folds, score_fn=score_fn_factory(), **self.coral_kwargs
        )
        second = compute_oof_and_insample(
            self.source, self.reference, self.folds, score_fn=score_fn_factory(), **self.coral_kwargs
        )
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_experiment_b_row_matches_hand_quantile(self):
        oof = np.arange(20, dtype=np.float64)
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

    def test_validation_roundtrip(self):
        oof, in_sample, _ = compute_oof_and_insample(
            self.source, self.reference, self.folds, score_fn=score_fn_factory(), **self.coral_kwargs
        )
        summary = {
            "score_calibration": {
                "out_of_fold_reference_scores": {"coral": {"maximum": float(np.max(oof)), "median": float(np.median(oof))}},
                "in_sample_reference_scores": {"coral": {"maximum": float(np.max(in_sample))}},
            }
        }
        check = validate_oof_against_summary(oof, in_sample, summary)
        self.assertTrue(check["oof_max_match"] and check["oof_median_match"] and check["in_sample_max_match"])
        shifted = oof + 1e-3
        check = validate_oof_against_summary(shifted, in_sample, summary)
        self.assertFalse(check["oof_max_match"])


if __name__ == "__main__":
    unittest.main()
