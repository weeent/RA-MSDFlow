"""RD++ + RA (reference alignment) supplement runner.

复用论文主表 RD++ 的 source-only 权重（``final.pt``：proj / decoder / bn），冻结全部
模块，仅新增 Shrinkage CORAL 特征对齐：

- 对齐位置：encoder（ImageNet WRN-50-2）输出的三个尺度特征，进入 projection 之前，
  各尺度独立拟合 ``source clean train normals -> target 20-shot reference`` 的 CORAL；
- 异常图：``cal_anomaly_map(对齐特征, decoder(bottleneck(projection(对齐特征))))``，
  与作者实现相同的逐尺度 cosine 图求和 + gaussian(sigma=4) + max 图像分数；
  作者 ``cal_anomaly_map`` 只处理 batch 第 0 维，因此评分保持逐张（batch=1）；
- 参考图 OOF：5 折交叉拟合（折划分 seed 与 RA-MSDFlow 完全一致），留出参考图经
  对齐路径评分，得到经验尾校准分数；RD++（无 RA）行的校准分数为参考图 raw 路径
  分数（该路径不依赖参考拟合，无泄漏）；
- reference / evaluation 的 base_id 清单直接取自 RA-MSDFlow 主表运行
  （summary.reference_base_ids 与 predictions.jsonl），保证与主方法同一批图。

不训练任何模块；仅推理 + CPU float64 CORAL 拟合。anomaly map 不落盘。
"""

from __future__ import annotations

import contextlib
import hashlib
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from common_sup import binary_auroc, rates_at_threshold, unit_tag


# ---------------------------------------------------------------------------
# Multi-scale CORAL aligner
# ---------------------------------------------------------------------------

class MultiScaleCoralAligner:
    """Per-scale Shrinkage CORAL on ``[B,C,H,W]`` feature maps."""

    def __init__(self, *, coral_shrinkage: float, coral_max_patches: int, patch_seed: int) -> None:
        self.coral_shrinkage = float(coral_shrinkage)
        self.coral_max_patches = int(coral_max_patches)
        self.patch_seed = int(patch_seed)
        self.coral_per_scale: list[Any] | None = None

    def _new_coral(self) -> Any:
        from msdflow.reference_alignment import ShrinkageCoral

        return ShrinkageCoral(
            shrinkage=self.coral_shrinkage,
            max_patches=self.coral_max_patches,
            patch_seed=self.patch_seed,
        )

    def fit(self, source_maps: Sequence[Tensor], reference_maps: Sequence[Tensor]) -> "MultiScaleCoralAligner":
        if len(source_maps) != len(reference_maps):
            raise ValueError("source/reference scale count mismatch")
        if self.coral_per_scale is not None:
            raise RuntimeError("aligner is already fitted")
        self.coral_per_scale = [
            self._new_coral().fit(source_maps[scale], reference_maps[scale])
            for scale in range(len(source_maps))
        ]
        return self

    def apply(self, maps: Sequence[Tensor]) -> list[Tensor]:
        if self.coral_per_scale is None:
            raise RuntimeError("aligner is not fitted")
        if len(maps) != len(self.coral_per_scale):
            raise ValueError("feature scale count mismatch against fitted aligner")
        return [coral.apply(maps[scale]) for scale, coral in enumerate(self.coral_per_scale)]

    def rel_frobenius(self, other: "MultiScaleCoralAligner") -> list[float]:
        if self.coral_per_scale is None or other.coral_per_scale is None:
            raise RuntimeError("both aligners must be fitted")
        distances = []
        for fold_coral, full_coral in zip(self.coral_per_scale, other.coral_per_scale):
            full = full_coral.transform.detach().cpu().to(torch.float64)
            fold = fold_coral.transform.detach().cpu().to(torch.float64)
            distances.append(float(torch.linalg.matrix_norm(fold - full).item() / torch.linalg.matrix_norm(full).item()))
        return distances


def stack_per_scale(per_image_maps: Sequence[Sequence[Tensor]]) -> list[Tensor]:
    scale_count = len(per_image_maps[0])
    return [torch.cat([maps[scale] for maps in per_image_maps], dim=0) for scale in range(scale_count)]


def select_per_scale(stacked: Sequence[Tensor], indices: Sequence[int]) -> list[Tensor]:
    picked = [int(index) for index in indices]
    return [stacked[scale][picked] for scale in range(len(stacked))]


# ---------------------------------------------------------------------------
# RD++ pipeline wrapper (author modules imported lazily)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def author_repository(repository: str | Path):
    repository_str = str(Path(repository).resolve())
    sys.path.insert(0, repository_str)
    try:
        yield
    finally:
        if repository_str in sys.path:
            sys.path.remove(repository_str)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_author_image(path: str | Path, image_size: int = 256):
    """复刻作者 ``MVTecDataset_test.__getitem__`` 的图像预处理。

    作者的 ``get_data_transforms`` 只有 ``Normalize + ToTensor``（无 resize），
    缩放发生在他们 Dataset 内部：``cv2.imread -> BGR2RGB -> /255 ->
    cv2.resize((256,256)) -> transform``。绕过其 Dataset 时必须在此补上同样的
    resize，否则大尺寸原图（RobustAD 为 2560x2560）会把 encoder 特征放大
    100 倍（内存爆炸 + 异常图分辨率错误）。
    """

    import cv2

    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"cv2.imread failed: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image / 255.0, (int(image_size), int(image_size)))
    return image


class RdppScorer:
    """Frozen RD++ modules; author construction order and checkpoint layout."""

    def __init__(self, repository: str | Path, checkpoint: str | Path, device: torch.device, image_size: int = 256) -> None:
        self.device = device
        self.image_size = int(image_size)
        self.checkpoint_sha256 = file_sha256(checkpoint)
        with author_repository(repository):
            from dataset.dataset import get_data_transforms
            from model.de_resnet import de_wide_resnet50_2
            from model.resnet import wide_resnet50_2
            from utils.utils_test import cal_anomaly_map
            from utils.utils_train import MultiProjectionLayer

            self._cal_anomaly_map = cal_anomaly_map
            self.transform, _ = get_data_transforms(self.image_size, self.image_size)
            encoder, bottleneck = wide_resnet50_2(pretrained=True)
            self.encoder = encoder.to(device).eval()
            self.bottleneck = bottleneck.to(device)
            self.decoder = de_wide_resnet50_2(pretrained=False).to(device)
            self.projection = MultiProjectionLayer(base=64).to(device)
            saved = torch.load(str(checkpoint), map_location="cpu")
            self.projection.load_state_dict(saved["proj"])
            self.decoder.load_state_dict(saved["decoder"])
            self.bottleneck.load_state_dict(saved["bn"])
        self.encoder.requires_grad_(False)
        self.projection.eval().requires_grad_(False)
        self.bottleneck.eval().requires_grad_(False)
        self.decoder.eval().requires_grad_(False)

    @torch.inference_mode()
    def encode_image(self, image: Tensor) -> list[Tensor]:
        """Single image ``[3,H,W]`` -> encoder feature maps on CPU."""

        features = self.encoder(image.unsqueeze(0).to(self.device))
        return [feature.detach().float().cpu() for feature in features]

    @torch.inference_mode()
    def encode_paths(self, paths: Sequence[str]) -> list[list[Tensor]]:
        """按作者预处理（含 256x256 resize）逐张编码。"""

        encoded: list[list[Tensor]] = []
        for path in paths:
            image = self.transform(load_author_image(path, self.image_size))
            encoded.append(self.encode_image(image))
        return encoded

    @torch.inference_mode()
    def image_score(self, maps: Sequence[Tensor], aligner: MultiScaleCoralAligner | None = None) -> float:
        """Author scoring on aligned (or raw) features; batch size 1."""

        from scipy.ndimage import gaussian_filter

        used = [maps[scale] for scale in range(len(maps))]
        if aligner is not None:
            used = aligner.apply(used)
        used_gpu = [feature.to(self.device, non_blocking=True) for feature in used]
        projected = self.projection(used_gpu)
        reconstructed = self.decoder(self.bottleneck(projected))
        anomaly_map, _ = self._cal_anomaly_map(used_gpu, reconstructed, self.image_size, amap_mode="a")
        anomaly_map = gaussian_filter(anomaly_map, sigma=4)
        score = float(np.max(anomaly_map))
        if not np.isfinite(score):
            raise FloatingPointError("RD++ produced a non-finite image score")
        return score


# ---------------------------------------------------------------------------
# Unit runner
# ---------------------------------------------------------------------------

def run_unit(unit: Mapping[str, Any], manifest: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    from common_sup import read_json, read_jsonl, resolve_path
    from msdflow.score_calibration import EmpiricalTailCalibrator
    from unit_context import (
        crossfit_folds_for_unit,
        load_job_config,
        load_reference_and_source_records,
        resolve_workspace,
    )

    started = time.perf_counter()
    workspace_root = manifest["workspace_root"]
    archive_root = manifest["archive_root"]
    config = load_job_config(resolve_path(unit["config"], workspace_root), workspace_root)
    summary = read_json(resolve_path(unit["summary"], workspace_root))
    predictions = read_jsonl(resolve_path(unit["predictions"], workspace_root))

    checkpoint_path = resolve_path(unit["checkpoint"], archive_root)
    scorer = RdppScorer(
        repository=resolve_path(manifest["rdpp_repository"], workspace_root),
        checkpoint=checkpoint_path,
        device=device,
        image_size=int(config.get("image_size", 256)),
    )

    records = load_reference_and_source_records(resolve_workspace(config, "manifest"), config, summary)
    reference_paths = [record.image_path for record in records["reference_records"]]
    eval_paths = [str(row["image_path"]) for row in predictions]
    eval_labels = [int(row["label"]) for row in predictions]

    encode_started = time.perf_counter()
    source_stack = stack_per_scale(scorer.encode_paths([record.image_path for record in records["source_records"]]))
    reference_per_image = scorer.encode_paths(reference_paths)
    reference_stack = stack_per_scale(reference_per_image)
    eval_per_image = scorer.encode_paths(eval_paths)
    encode_seconds = time.perf_counter() - encode_started

    aligner_params = dict(
        coral_shrinkage=float(config.get("coral_shrinkage", 0.1)),
        coral_max_patches=int(config.get("coral_max_patches", 20000)),
        patch_seed=int(config.get("reference_seed", 9826)),
    )
    fit_started = time.perf_counter()
    aligner_full = MultiScaleCoralAligner(**aligner_params).fit(source_stack, reference_stack)
    full_fit_seconds = time.perf_counter() - fit_started

    score_started = time.perf_counter()
    rdpp_scores = [scorer.image_score(maps) for maps in eval_per_image]
    ra_scores = [scorer.image_score(maps, aligner_full) for maps in eval_per_image]
    raw_reference_scores = [scorer.image_score(maps) for maps in reference_per_image]
    eval_scoring_seconds = time.perf_counter() - score_started

    folds = crossfit_folds_for_unit(config, summary)
    reference_count = len(reference_per_image)
    oof_ra = np.full(reference_count, np.nan, dtype=np.float64)
    fold_records: list[dict[str, Any]] = []
    oof_started = time.perf_counter()
    for fold_index, (fit_indices, held_out_indices) in enumerate(folds):
        fold_started = time.perf_counter()
        aligner_fold = MultiScaleCoralAligner(**aligner_params).fit(
            source_stack, select_per_scale(reference_stack, fit_indices)
        )
        fold_distances = aligner_fold.rel_frobenius(aligner_full)
        held_scores = [
            scorer.image_score(reference_per_image[index], aligner_fold) for index in held_out_indices
        ]
        oof_ra[list(held_out_indices)] = np.asarray(held_scores, dtype=np.float64)
        fold_records.append(
            {
                "fold": fold_index,
                "fit_indices": [int(i) for i in fit_indices],
                "held_out_indices": [int(i) for i in held_out_indices],
                "held_out_scores": [float(v) for v in held_scores],
                "rel_frobenius_vs_full_per_scale": fold_distances,
                "seconds": time.perf_counter() - fold_started,
            }
        )
    if not np.isfinite(oof_ra).all():
        raise RuntimeError("cross-fitting did not score every reference sample exactly once")
    oof_seconds = time.perf_counter() - oof_started

    alpha = 1.0 - float(config.get("calibration_quantile", 0.95))
    calibrator_ra = EmpiricalTailCalibrator.fit(oof_ra.tolist(), alpha=alpha)
    calibrator_raw = EmpiricalTailCalibrator.fit(raw_reference_scores, alpha=alpha)
    threshold_ra = float(calibrator_ra.threshold)
    threshold_raw = float(calibrator_raw.threshold)
    fpr_ra, tpr_ra = rates_at_threshold(eval_labels, ra_scores, threshold_ra)
    fpr_raw, tpr_raw = rates_at_threshold(eval_labels, rdpp_scores, threshold_raw)

    prediction_rows = []
    for index, row in enumerate(predictions):
        prediction_rows.append(
            {
                "base_id": str(row["base_id"]),
                "label": eval_labels[index],
                "rdpp_score": float(rdpp_scores[index]),
                "rdpp_ra_score": float(ra_scores[index]),
                "rdpp_score_calibrated": float(calibrator_raw.transform([rdpp_scores[index]])[0]),
                "rdpp_ra_score_calibrated": float(calibrator_ra.transform([ra_scores[index]])[0]),
            }
        )

    metrics_rows = [
        {
            "method": "rdpp",
            "threshold": threshold_raw,
            "normal_fpr": fpr_raw,
            "anomaly_tpr": tpr_raw,
            "image_auroc": binary_auroc(eval_labels, rdpp_scores),
            "calibration_samples": calibrator_raw.sample_count,
            "calibration_source": "raw reference scores (no alignment, reference-independent path)",
        },
        {
            "method": "rdpp_ra",
            "threshold": threshold_ra,
            "normal_fpr": fpr_ra,
            "anomaly_tpr": tpr_ra,
            "image_auroc": binary_auroc(eval_labels, ra_scores),
            "calibration_samples": calibrator_ra.sample_count,
            "calibration_source": "5-fold out-of-fold aligned reference scores",
        },
    ]

    base_ids = [record.base_id for record in records["reference_records"]]
    summary_out = {
        "unit": unit_tag(unit),
        "category": unit["category"],
        "seed": int(unit["seed"]),
        "environment": unit["environment"],
        "checkpoint": {"path": str(checkpoint_path), "sha256": scorer.checkpoint_sha256},
        "aligner_params": aligner_params,
        "eval_image_count": len(eval_paths),
        "reference_base_ids": base_ids,
        "fold_split": [
            {
                "fold": record["fold"],
                "fit_base_ids": sorted(base_ids[i] for i in record["fit_indices"]),
                "held_out_base_ids": sorted(base_ids[i] for i in record["held_out_indices"]),
            }
            for record in fold_records
        ],
        "oof_ra_scores": [float(v) for v in oof_ra],
        "raw_reference_scores": [float(v) for v in raw_reference_scores],
        "metrics": metrics_rows,
        "folds": fold_records,
        "timing_seconds": {
            "encode": encode_seconds,
            "full_fit": full_fit_seconds,
            "eval_scoring": eval_scoring_seconds,
            "oof_folds": oof_seconds,
            "total": time.perf_counter() - started,
        },
    }
    return {"summary": summary_out, "predictions": prediction_rows, "metrics": metrics_rows}
