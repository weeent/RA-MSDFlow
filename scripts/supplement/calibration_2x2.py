"""Experiment A (in-sample maximum + empirical tail) — pure post-processing.

论文 2x2 校准对照的第一格：校准分数取 in-sample CORAL 参考分数（summary.json 已保存
其 maximum），报警规则 ``s_query > max_i a_i`` 等价于 n=20、alpha=0.05 下的 empirical
tail。同一批 query 的原始 ``coral_score`` 直接来自论文运行的 predictions.jsonl，
因此本实验零推理、不改变任何模型输出。
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from common_sup import binary_auroc, rates_at_threshold


def experiment_a_row(summary: Mapping[str, Any], predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    calibration = summary["score_calibration"]
    threshold = float(calibration["in_sample_reference_scores"]["coral"]["maximum"])
    labels = [int(row["label"]) for row in predictions]
    scores = [float(row["coral_score"]) for row in predictions]
    fpr, tpr = rates_at_threshold(labels, scores, threshold)
    return {
        "cell": "in_sample_x_empirical_tail",
        "threshold": threshold,
        "normal_fpr": fpr,
        "anomaly_tpr": tpr,
        "image_auroc": binary_auroc(labels, scores),
        "normal_samples": int(sum(label == 0 for label in labels)),
        "anomaly_samples": int(sum(label == 1 for label in labels)),
        "calibration_samples": int(calibration["calibrators"]["coral"]["sample_count"]),
        "threshold_rule": "query_score > max(in_sample_reference_scores)",
    }


def paper_cell_row(summary: Mapping[str, Any], predictions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """论文已报告的一格（OOF 参考分数 + empirical tail），用作一致性锚点。"""

    calibration = summary["score_calibration"]
    threshold = float(calibration["calibrators"]["coral"]["common_threshold"])
    labels = [int(row["label"]) for row in predictions]
    scores = [float(row["coral_score_calibrated"]) for row in predictions]
    fpr, tpr = rates_at_threshold(labels, scores, threshold)
    return {
        "cell": "out_of_fold_x_empirical_tail (paper)",
        "threshold": threshold,
        "normal_fpr": fpr,
        "anomaly_tpr": tpr,
        "image_auroc": binary_auroc(labels, [float(row["coral_score"]) for row in predictions]),
        "normal_samples": int(sum(label == 0 for label in labels)),
        "anomaly_samples": int(sum(label == 1 for label in labels)),
        "calibration_samples": int(calibration["calibrators"]["coral"]["sample_count"]),
        "threshold_rule": "query_calibrated_score > common_threshold(2.9957)",
    }


def in_sample_crosscheck(summary: Mapping[str, Any]) -> dict[str, Any]:
    calibration = summary["score_calibration"]
    in_sample = calibration["in_sample_reference_scores"]["coral"]
    calibrator = calibration["calibrators"]["coral"]
    return {
        "in_sample_maximum": float(in_sample["maximum"]),
        "in_sample_median": float(in_sample["median"]),
        "oof_maximum": float(calibration["out_of_fold_reference_scores"]["coral"]["maximum"]),
        "oof_median": float(calibration["out_of_fold_reference_scores"]["coral"]["median"]),
        # calibrator.raw_score_* 统计来自 OOF 参考分数，可交叉核对
        "calibrator_raw_max": float(calibrator["raw_score_max"]),
        "calibrator_raw_median": float(calibrator["raw_score_median"]),
        "consistency_oof_max_equals_calibrator_raw_max": bool(
            abs(float(calibration["out_of_fold_reference_scores"]["coral"]["maximum"]) - float(calibrator["raw_score_max"]))
            <= 1e-9 * max(1.0, abs(float(calibrator["raw_score_max"])))
        ),
    }
