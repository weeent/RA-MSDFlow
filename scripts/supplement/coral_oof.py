"""Experiment B (out-of-fold reference scores + empirical 95% quantile threshold).

重建论文 CORAL 分支的 out-of-fold 参考分数向量。论文入口在交叉拟合每一折时
会顺带训练 OT-CFM 适配器；本模块只复用其中 CORAL 的拟合与评分（CORAL 拟合不依赖
OT-CFM），折划分、CORAL 超参数、评分路径与 ``msdflow.cli.reference_otcfm`` 完全一致：

- 折划分：``crossfit_folds(20, calibration_folds, seed=train_seed + environment_index)``；
- CORAL：``ShrinkageCoral(shrinkage, max_patches, patch_seed=reference_seed)``；
- 评分：冻结 scorer 在 ``clean_anchor_mode`` 下的图像分数（与论文同一 pipeline）。

因此重算的 OOF 向量应与论文运行的 summary 记录一致（maximum/median 校验作为复现门控）。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from common_sup import rates_at_threshold, unit_tag


# Tensor 类型仅作注解；torch 延迟到运行时再导入，保持本模块可在无 torch 环境
# 下做纯后处理（experiment_b_row / folds_match_summary）。
ScoreFn = Callable[[Any], list[float]]


def compute_oof_and_insample(
    source_features: Tensor,
    reference_features: Tensor,
    folds: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    coral_shrinkage: float,
    coral_max_patches: int,
    patch_seed: int,
    score_fn: ScoreFn,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """逐折拟合 CORAL 并给留出参考评分；再给全量拟合的 in-sample 分数。

    返回 ``(oof_vector, in_sample_vector, fold_records)``。oof_vector 顺序与
    ``reference_features`` 行序一致。
    """

    from msdflow.reference_alignment import ShrinkageCoral

    reference_count = reference_features.shape[0]
    oof = np.full(reference_count, np.nan, dtype=np.float64)
    fold_records: list[dict[str, Any]] = []
    coral_kwargs = dict(
        shrinkage=float(coral_shrinkage),
        max_patches=int(coral_max_patches),
        patch_seed=int(patch_seed),
    )
    for fold_index, (fit_indices, held_out_indices) in enumerate(folds):
        started = time.perf_counter()
        coral = ShrinkageCoral(**coral_kwargs).fit(
            source_features, reference_features[list(fit_indices)]
        )
        held_scores = score_fn(coral.apply(reference_features[list(held_out_indices)]))
        oof[list(held_out_indices)] = np.asarray(held_scores, dtype=np.float64)
        fold_records.append(
            {
                "fold": fold_index,
                "fit_indices": [int(i) for i in fit_indices],
                "held_out_indices": [int(i) for i in held_out_indices],
                "held_out_scores": [float(v) for v in held_scores],
                "seconds": time.perf_counter() - started,
            }
        )
    if not np.isfinite(oof).all():
        raise RuntimeError("cross-fitting did not score every reference sample exactly once")
    coral_full = ShrinkageCoral(**coral_kwargs).fit(source_features, reference_features)
    in_sample = np.asarray(score_fn(coral_full.apply(reference_features)), dtype=np.float64)
    return oof, in_sample, fold_records


def experiment_b_row(
    oof_scores: Sequence[float],
    predictions: Sequence[Mapping[str, Any]],
    *,
    calibration_quantile: float = 0.95,
) -> dict[str, Any]:
    labels = [int(row["label"]) for row in predictions]
    scores = [float(row["coral_score"]) for row in predictions]
    threshold = float(np.quantile(np.asarray(oof_scores, dtype=np.float64), calibration_quantile, method="linear"))
    fpr, tpr = rates_at_threshold(labels, scores, threshold)
    from common_sup import binary_auroc

    return {
        "cell": "out_of_fold_x_quantile95",
        "threshold": threshold,
        "normal_fpr": fpr,
        "anomaly_tpr": tpr,
        "image_auroc": binary_auroc(labels, scores),
        "normal_samples": int(sum(label == 0 for label in labels)),
        "anomaly_samples": int(sum(label == 1 for label in labels)),
        "calibration_samples": int(len(oof_scores)),
        "threshold_rule": f"query_score > quantile(oof_reference_scores, {calibration_quantile})",
    }


def validate_oof_against_summary(
    oof_scores: Sequence[float],
    in_sample_scores: Sequence[float],
    summary: Mapping[str, Any],
    *,
    atol: float = 1e-6,
) -> dict[str, Any]:
    calibration = summary["score_calibration"]
    summary_oof = calibration["out_of_fold_reference_scores"]["coral"]
    summary_insample = calibration["in_sample_reference_scores"]["coral"]
    computed_oof_max = float(np.max(oof_scores))
    computed_oof_median = float(np.median(oof_scores))
    computed_insample_max = float(np.max(in_sample_scores))
    check = {
        "computed_oof_max": computed_oof_max,
        "summary_oof_max": float(summary_oof["maximum"]),
        "computed_oof_median": computed_oof_median,
        "summary_oof_median": float(summary_oof["median"]),
        "computed_in_sample_max": computed_insample_max,
        "summary_in_sample_max": float(summary_insample["maximum"]),
    }
    check["oof_max_match"] = bool(abs(check["computed_oof_max"] - check["summary_oof_max"]) <= atol)
    check["oof_median_match"] = bool(abs(check["computed_oof_median"] - check["summary_oof_median"]) <= atol)
    check["in_sample_max_match"] = bool(abs(check["computed_in_sample_max"] - check["summary_in_sample_max"]) <= atol)
    return check


def folds_match_summary(
    folds: Sequence[tuple[Sequence[int], Sequence[int]]],
    reference_base_ids: Sequence[str],
    summary: Mapping[str, Any],
) -> bool:
    summary_folds = summary["score_calibration"]["folds"]
    if len(summary_folds) != len(folds):
        return False
    for (fit_indices, held_indices), recorded in zip(folds, summary_folds):
        fit_ids = sorted(reference_base_ids[i] for i in fit_indices)
        held_ids = sorted(reference_base_ids[i] for i in held_indices)
        if fit_ids != sorted(recorded["fit_base_ids"]) or held_ids != sorted(recorded["held_out_base_ids"]):
            return False
    return True
