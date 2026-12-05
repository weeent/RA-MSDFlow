"""Rebuttal supplement shared helpers (numpy only).

所有补测脚本共用的作业清单读取、指标计算与结果落盘工具。
刻意不 import torch / msdflow，使实验 A 的后处理与单测可在无 GPU 环境运行。
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------

def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_json(payload: Any, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> None:
    if not rows:
        raise ValueError("refusing to write an empty result table")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def resolve_path(raw: str | Path, root: str | Path) -> Path:
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else Path(root) / candidate


# ---------------------------------------------------------------------------
# Metrics (mirrors envfm.evaluation.metrics semantics)
# ---------------------------------------------------------------------------

def binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Rank-based AUROC with average ranks for ties (Mann-Whitney U)."""

    labels_arr = np.asarray(labels, dtype=np.int64)
    scores_arr = np.asarray(scores, dtype=np.float64)
    positive = labels_arr == 1
    positive_count = int(positive.sum())
    negative_count = int(labels_arr.size - positive_count)
    if positive_count == 0 or negative_count == 0:
        raise ValueError("AUROC needs at least one positive and one negative label")
    order = np.argsort(scores_arr, kind="mergesort")
    sorted_scores = scores_arr[order]
    ranks = np.empty(scores_arr.size, dtype=np.float64)
    index = 0
    while index < scores_arr.size:
        end = index
        while end + 1 < scores_arr.size and sorted_scores[end + 1] == sorted_scores[index]:
            end += 1
        # average of 1-based ranks index+1 .. end+1
        ranks[order[index : end + 1]] = 0.5 * (index + end) + 1.0
        index = end + 1
    rank_sum = float(ranks[positive].sum())
    return (rank_sum - positive_count * (positive_count + 1) / 2.0) / (positive_count * negative_count)


def rates_at_threshold(
    labels: Sequence[int], scores: Sequence[float], threshold: float
) -> tuple[float, float]:
    """FPR / TPR under the strict ``score > threshold`` decision rule."""

    labels_arr = np.asarray(labels, dtype=np.int64)
    scores_arr = np.asarray(scores, dtype=np.float64)
    normal = labels_arr == 0
    anomaly = labels_arr == 1
    if not normal.any() or not anomaly.any():
        raise ValueError("FPR/TPR need at least one normal and one anomaly sample")
    fpr = float(np.mean(scores_arr[normal] > threshold))
    tpr = float(np.mean(scores_arr[anomaly] > threshold))
    return fpr, tpr


# ---------------------------------------------------------------------------
# Unit bookkeeping
# ---------------------------------------------------------------------------

REQUIRED_UNIT_FIELDS = ("category", "seed", "environment", "config", "summary", "predictions")


def validate_units(units: Sequence[Mapping[str, Any]]) -> None:
    seen = set()
    for unit in units:
        missing = [field for field in REQUIRED_UNIT_FIELDS if not unit.get(field)]
        if missing:
            raise ValueError(f"unit is missing fields {missing}: {unit!r}")
        key = (unit["category"], int(unit["seed"]), unit["environment"])
        if key in seen:
            raise ValueError(f"duplicate unit {key}")
        seen.add(key)


def unit_tag(unit: Mapping[str, Any]) -> str:
    return f"{unit['category']}_seed{int(unit['seed'])}_{unit['environment']}"


def macro_aggregate(rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> dict[str, float]:
    """Unweighted mean of the requested numeric keys over per-unit rows."""

    aggregate: dict[str, float] = {}
    for key in keys:
        values = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
        if values:
            aggregate[key + "_macro"] = float(np.mean(values))
            aggregate[key + "_std"] = float(np.std(values, ddof=0))
    return aggregate
