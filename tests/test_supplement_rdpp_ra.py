"""Multi-scale CORAL aligner tests for the RD++ + RA supplement (synthetic tensors)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "supplement"))

from rdpp_ra import (  # noqa: E402
    MultiScaleCoralAligner,
    load_author_image,
    select_per_scale,
    stack_per_scale,
)

try:
    import cv2  # noqa: F401

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class LoadAuthorImageTest(unittest.TestCase):
    """作者预处理复刻：任意大原图必须被缩放到目标尺寸。"""

    @unittest.skipIf(not HAS_CV2, "cv2 not available")
    def test_large_image_is_resized_to_target(self):
        import tempfile
        import os

        large = (np.random.rand(2560, 1280, 3) * 255).astype(np.uint8)[:, :, ::-1]  # BGR
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            path = handle.name
        try:
            cv2.imwrite(path, large)
            image = load_author_image(path, 256)
            self.assertEqual(image.shape, (256, 256, 3))
            self.assertTrue(np.isfinite(image).all())
            self.assertLessEqual(float(image.max()), 1.0 + 1e-6)
        finally:
            os.unlink(path)


class StackHelperTest(unittest.TestCase):
    def test_stack_and_select_roundtrip(self):
        per_image = [
            [torch.full((1, 4, 8, 8), float(index)), torch.full((1, 2, 4, 4), float(index) + 0.5)]
            for index in range(5)
        ]
        stacked = stack_per_scale(per_image)
        self.assertEqual(stacked[0].shape, (5, 4, 8, 8))
        self.assertEqual(stacked[1].shape, (5, 2, 4, 4))
        picked = select_per_scale(stacked, [4, 1, 3])
        torch.testing.assert_close(picked[0], torch.cat([stacked[0][4:5], stacked[0][1:2], stacked[0][3:4]]))
        self.assertEqual(picked[1].shape, (3, 2, 4, 4))


class AlignerTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(2)
        self.source = [torch.randn(6, 8, 4, 4), torch.randn(6, 4, 8, 8)]
        self.reference = [torch.randn(20, 8, 4, 4) + 1.0, torch.randn(20, 4, 8, 8) - 0.5]
        self.params = dict(coral_shrinkage=0.1, coral_max_patches=2000, patch_seed=9)

    def test_fit_apply_preserves_shapes(self):
        aligner = MultiScaleCoralAligner(**self.params).fit(self.source, self.reference)
        aligned = aligner.apply([self.reference[0][:2], self.reference[1][:3]])
        self.assertEqual(aligned[0].shape, self.reference[0][:2].shape)
        self.assertEqual(aligned[1].shape, self.reference[1][:3].shape)
        self.assertTrue(torch.isfinite(aligned[0]).all())

    def test_unfitted_and_scale_mismatch_raise(self):
        aligner = MultiScaleCoralAligner(**self.params)
        with self.assertRaises(RuntimeError):
            aligner.apply([self.reference[0][:1]])
        aligner.fit(self.source, self.reference)
        with self.assertRaises(ValueError):
            aligner.apply([self.reference[0][:1]])

    def test_fold_fit_and_distance(self):
        from msdflow.score_calibration import crossfit_folds

        aligner_full = MultiScaleCoralAligner(**self.params).fit(self.source, self.reference)
        folds = crossfit_folds(20, 5, seed=13)
        fit_indices, held_indices = folds[0]
        aligner_fold = MultiScaleCoralAligner(**self.params).fit(
            self.source, select_per_scale(self.reference, fit_indices)
        )
        distances = aligner_fold.rel_frobenius(aligner_full)
        self.assertEqual(len(distances), 2)
        self.assertTrue(all(np.isfinite(value) and value >= 0.0 for value in distances))
        held_scores = [
            float(
                aligner_fold.apply(
                    [self.reference[0][index : index + 1], self.reference[1][index : index + 1]]
                )[0].mean()
            )
            for index in held_indices
        ]
        self.assertEqual(len(held_scores), len(held_indices))
        self.assertTrue(all(np.isfinite(value) for value in held_scores))

    def test_determinism(self):
        first = MultiScaleCoralAligner(**self.params).fit(self.source, self.reference)
        second = MultiScaleCoralAligner(**self.params).fit(self.source, self.reference)
        for coral_a, coral_b in zip(first.coral_per_scale, second.coral_per_scale):
            torch.testing.assert_close(coral_a.transform, coral_b.transform)


if __name__ == "__main__":
    unittest.main()
