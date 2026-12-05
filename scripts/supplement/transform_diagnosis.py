"""16/20 transform diagnosis (P0).

审稿关注点：论文的校准阈值来自「每折 T_16 变换下留出参考的 OOF 分数」，而正式
query 分数由「全量 20 参考拟合的 T_20 变换」产生，两者不是同一个变换。本诊断对
同一批未参与任何拟合的正常 query，比较 T_16 与 T_20 下的分数与误报：

- 变换差异：每折 ``rel_frobenius = ||T_16 - T_20||_F / ||T_20||_F``；
- 分数漂移：逐 query ``s_16 - s_20`` 的 mean/median/p95/max；
- 误报对比：两个路径共用「OOF(T_16) 经验尾校准器」，比较 FPR(common_threshold)，
  以及各自 OOF 95% 分位数阈值下的 FPR；
- 附带复现校验：本模块重算的 OOF(T_16) 向量 max/median 应与论文 summary 一致。

正常 query 的 T_16 分数取 5 折的平均（每折分数也完整落盘）。
"""

from __future__ import annotations

import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from common_sup import unit_tag


ScoreFn = Callable[[Tensor], list[float]]


def diagnosis_core(
    source_features: Tensor,
    reference_features: Tensor,
    eval_normal_features: Tensor,
    folds: Sequence[tuple[Sequence[int], Sequence[int]]],
    *,
    coral_shrinkage: float,
    coral_max_patches: int,
    patch_seed: int,
    alpha: float,
    score_fn: ScoreFn,
) -> dict[str, Any]:
    from msdflow.reference_alignment import ShrinkageCoral
    from msdflow.score_calibration import EmpiricalTailCalibrator

    coral_kwargs = dict(
        shrinkage=float(coral_shrinkage),
        max_patches=int(coral_max_patches),
        patch_seed=int(patch_seed),
    )
    started = time.perf_counter()
    coral_full = ShrinkageCoral(**coral_kwargs).fit(source_features, reference_features)
    s20 = np.asarray(score_fn(coral_full.apply(eval_normal_features)), dtype=np.float64)

    reference_count = reference_features.shape[0]
    oof16 = np.full(reference_count, np.nan, dtype=np.float64)
    fold_rows: list[dict[str, Any]] = []
    per_fold_scores: list[np.ndarray] = []
    for fold_index, (fit_indices, held_out_indices) in enumerate(folds):
        fold_started = time.perf_counter()
        coral_fold = ShrinkageCoral(**coral_kwargs).fit(
            source_features, reference_features[list(fit_indices)]
        )
        transform_full = coral_full.transform.detach().cpu().to(torch.float64)
        transform_fold = coral_fold.transform.detach().cpu().to(torch.float64)
        rel_fro = float(
            torch.linalg.matrix_norm(transform_fold - transform_full).item()
            / torch.linalg.matrix_norm(transform_full).item()
        )
        s16_fold = np.asarray(score_fn(coral_fold.apply(eval_normal_features)), dtype=np.float64)
        per_fold_scores.append(s16_fold)
        held_scores = score_fn(coral_fold.apply(reference_features[list(held_out_indices)]))
        oof16[list(held_out_indices)] = np.asarray(held_scores, dtype=np.float64)
        shift = s16_fold - s20
        fold_rows.append(
            {
                "fold": fold_index,
                "rel_frobenius": rel_fro,
                "shift_mean": float(np.mean(shift)),
                "shift_median": float(np.median(shift)),
                "shift_abs_p95": float(np.quantile(np.abs(shift), 0.95, method="linear")),
                "shift_abs_max": float(np.max(np.abs(shift))),
                "held_out_scores": [float(v) for v in held_scores],
                "seconds": time.perf_counter() - fold_started,
            }
        )
    if not np.isfinite(oof16).all():
        raise RuntimeError("cross-fitting did not score every reference sample exactly once")

    s16_mean = np.mean(np.stack(per_fold_scores, axis=0), axis=0)
    calibrator = EmpiricalTailCalibrator.fit(oof16.tolist(), alpha=alpha)
    common_threshold = float(calibrator.threshold)

    def false_alarm_rate(scores: np.ndarray, threshold: float) -> float:
        """全 normal query 的误报率 = P(score > threshold)。"""

        return float(np.mean(np.asarray(scores, dtype=np.float64) > threshold))

    decisions20 = np.asarray(calibrator.transform(s20.tolist()), dtype=np.float64)
    decisions16 = np.asarray(calibrator.transform(s16_mean.tolist()), dtype=np.float64)
    fpr20 = false_alarm_rate(decisions20, common_threshold)
    fpr16 = false_alarm_rate(decisions16, common_threshold)
    per_fold_fpr16 = []
    oof95_threshold = float(np.quantile(oof16, 0.95, method="linear"))
    for s16_fold in per_fold_scores:
        decisions_fold = np.asarray(calibrator.transform(s16_fold.tolist()), dtype=np.float64)
        per_fold_fpr16.append(float(np.mean(decisions_fold > common_threshold)))
    fpr20_oof95 = false_alarm_rate(s20, oof95_threshold)
    fpr16_oof95 = false_alarm_rate(s16_mean, oof95_threshold)

    return {
        "transform_rel_frobenius_per_fold": [row["rel_frobenius"] for row in fold_rows],
        "fold_rows": fold_rows,
        "shift_mean_of_fold_means": float(np.mean([row["shift_mean"] for row in fold_rows])),
        "shift_abs_p95_of_p95": float(np.max([row["shift_abs_p95"] for row in fold_rows])),
        "score_s20_stats": {
            "mean": float(np.mean(s20)),
            "median": float(np.median(s20)),
            "max": float(np.max(s20)),
        },
        "score_s16_mean_stats": {
            "mean": float(np.mean(s16_mean)),
            "median": float(np.median(s16_mean)),
            "max": float(np.max(s16_mean)),
        },
        "calibration": {
            "alpha": float(alpha),
            "common_threshold": common_threshold,
            "oof95_threshold": oof95_threshold,
            "calibration_sample_count": int(reference_count),
        },
        "fpr": {
            "t20_queries": fpr20,
            "t16_queries_mean_of_folds": fpr16,
            "t16_queries_per_fold": per_fold_fpr16,
            "delta_t16_minus_t20": float(fpr16 - fpr20),
            "t20_at_oof95": fpr20_oof95,
            "t16_at_oof95": fpr16_oof95,
        },
        "query_count": int(s20.shape[0]),
        "oof16_scores": [float(v) for v in oof16],
        "seconds_total": time.perf_counter() - started,
    }


def run_unit(unit: Mapping[str, Any], manifest: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    from common_sup import read_json, read_jsonl, resolve_path
    from unit_context import (
        build_pipeline,
        crossfit_folds_for_unit,
        encode_records,
        load_job_config,
        load_reference_and_source_records,
        resolve_workspace,
    )

    workspace_root = manifest["workspace_root"]
    config = load_job_config(resolve_path(unit["config"], workspace_root), workspace_root)
    summary_path = resolve_path(unit["summary"], workspace_root)
    predictions_path = resolve_path(unit["predictions"], workspace_root)
    summary = read_json(summary_path)
    predictions = read_jsonl(predictions_path)

    context = build_pipeline(config, device)
    records = load_reference_and_source_records(resolve_workspace(config, "manifest"), config, summary)
    source_features = encode_records(records["source_records"], context, config)
    reference_features = encode_records(records["reference_records"], context, config)
    normal_records = [
        records["record_by_base_id"][str(row["base_id"])]
        for row in predictions
        if int(row["label"]) == 0
    ]
    eval_normal_features = encode_records(normal_records, context, config)

    folds = crossfit_folds_for_unit(config, summary)
    result = diagnosis_core(
        source_features,
        reference_features,
        eval_normal_features,
        folds,
        coral_shrinkage=float(config.get("coral_shrinkage", 0.1)),
        coral_max_patches=int(config.get("coral_max_patches", 20000)),
        patch_seed=int(config.get("reference_seed", 9826)),
        alpha=1.0 - float(config.get("calibration_quantile", 0.95)),
        score_fn=context["score_fn"],
    )
    result["unit"] = unit_tag(unit)
    result["category"] = unit["category"]
    result["seed"] = int(unit["seed"])
    result["environment"] = unit["environment"]
    result["fold_split_matches_summary"] = bool(
        _folds_match(records["reference_records"], folds, summary)
    )
    return result


def _folds_match(reference_records: Sequence[Any], folds: Sequence[tuple[Sequence[int], Sequence[int]]], summary: Mapping[str, Any]) -> bool:
    from coral_oof import folds_match_summary

    base_ids = [record.base_id for record in reference_records]
    return folds_match_summary(folds, base_ids, summary)
