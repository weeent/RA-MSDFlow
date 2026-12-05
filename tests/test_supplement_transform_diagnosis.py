"""Transform 16/20 diagnosis core tests (synthetic tensors)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "supplement"))

from transform_diagnosis import diagnosis_core  # noqa: E402


class DiagnosisCoreTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(1)
        self.source = torch.randn(6, 8, 4, 4)
        self.reference = torch.randn(20, 8, 4, 4) + 1.0
        self.eval_normals = torch.randn(12, 8, 4, 4) + 0.5
        from msdflow.score_calibration import crossfit_folds

        self.folds = crossfit_folds(20, 5, seed=3)
        self.kwargs = dict(
            coral_shrinkage=0.1,
            coral_max_patches=2000,
            patch_seed=5,
            alpha=0.05,
            score_fn=lambda feats: [float(v) for v in feats.mean(dim=(1, 2, 3)).cpu()],
        )

    def test_structure_and_invariants(self):
        result = diagnosis_core(
            self.source, self.reference, self.eval_normals, self.folds, **self.kwargs
        )
        self.assertEqual(len(result["transform_rel_frobenius_per_fold"]), 5)
        self.assertTrue(all(value >= 0.0 for value in result["transform_rel_frobenius_per_fold"]))
        self.assertEqual(len(result["oof16_scores"]), 20)
        self.assertTrue(np.isfinite(np.asarray(result["oof16_scores"])).all())
        self.assertEqual(len(result["fold_rows"]), 5)
        for row in result["fold_rows"]:
            self.assertTrue(np.isfinite(row["shift_mean"]))
            self.assertGreaterEqual(row["shift_abs_p95"], 0.0)
        fpr = result["fpr"]
        for key in ("t20_queries", "t16_queries_mean_of_folds", "t20_at_oof95", "t16_at_oof95"):
            self.assertGreaterEqual(fpr[key], 0.0)
            self.assertLessEqual(fpr[key], 1.0)
        self.assertEqual(result["query_count"], 12)
        held = sorted(index for fit_indices, held_indices in self.folds for index in held_indices)
        self.assertEqual(held, list(range(20)))

    def test_determinism(self):
        first = diagnosis_core(self.source, self.reference, self.eval_normals, self.folds, **self.kwargs)
        second = diagnosis_core(self.source, self.reference, self.eval_normals, self.folds, **self.kwargs)
        np.testing.assert_array_equal(
            np.asarray(first["oof16_scores"]), np.asarray(second["oof16_scores"])
        )
        self.assertEqual(
            first["fpr"]["delta_t16_minus_t20"], second["fpr"]["delta_t16_minus_t20"]
        )


if __name__ == "__main__":
    unittest.main()
