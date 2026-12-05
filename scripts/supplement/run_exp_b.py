"""Experiment B CLI: rebuild CORAL out-of-fold reference scores + 95% quantile threshold.

对每个评估单元：按论文入口相同的折划分与 CORAL 超参重算 20 个 OOF 参考分数
（不训练 OT-CFM），以 ``quantile(oof, 0.95)`` 为阈值对论文运行的原始 query 分数
重新决策；同时以重算向量的 max/median 与论文 summary 校验复现一致性。

用法：
    python run_exp_b.py --manifest jobs_manifest.json --output-root <dir> \
        [--shard 0/4] [--device cuda:0]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_2x2 import experiment_a_row, in_sample_crosscheck  # noqa: E402
from common_sup import (  # noqa: E402
    macro_aggregate,
    read_json,
    read_jsonl,
    resolve_path,
    unit_tag,
    validate_units,
    write_csv,
    write_json,
)
from coral_oof import (  # noqa: E402
    compute_oof_and_insample,
    experiment_b_row,
    folds_match_summary,
    validate_oof_against_summary,
)
from unit_context import (  # noqa: E402
    build_pipeline,
    crossfit_folds_for_unit,
    encode_records,
    load_job_config,
    load_reference_and_source_records,
    resolve_workspace,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment B: OOF reference scores + quantile threshold")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", default="0/1", help="index/count unit sharding for multi-GPU runs")
    args = parser.parse_args()

    shard_index, shard_count = (int(part) for part in args.shard.split("/"))
    device = torch.device(args.device)
    manifest = read_json(args.manifest)
    units = manifest["units"]
    validate_units(units)
    units = [unit for index, unit in enumerate(units) if index % shard_count == shard_index]
    workspace_root = manifest["workspace_root"]
    output_root = Path(args.output_root)
    started = time.perf_counter()

    rows = []
    for unit in units:
        unit_started = time.perf_counter()
        tag = unit_tag(unit)
        config = load_job_config(resolve_path(unit["config"], workspace_root), workspace_root)
        summary = read_json(resolve_path(unit["summary"], workspace_root))
        predictions = read_jsonl(resolve_path(unit["predictions"], workspace_root))

        context = build_pipeline(config, device)
        records = load_reference_and_source_records(resolve_workspace(config, "manifest"), config, summary)
        source_features = encode_records(records["source_records"], context, config)
        reference_features = encode_records(records["reference_records"], context, config)
        folds = crossfit_folds_for_unit(config, summary)

        oof, in_sample, fold_records = compute_oof_and_insample(
            source_features,
            reference_features,
            folds,
            coral_shrinkage=float(config.get("coral_shrinkage", 0.1)),
            coral_max_patches=int(config.get("coral_max_patches", 20000)),
            patch_seed=int(config.get("reference_seed", 9826)),
            score_fn=context["score_fn"],
        )
        validation = validate_oof_against_summary(oof, in_sample, summary)
        split_match = folds_match_summary(folds, [r.base_id for r in records["reference_records"]], summary)
        if not (validation["oof_max_match"] and validation["oof_median_match"]):
            raise RuntimeError(
                f"{tag}: recomputed OOF statistics do not match the paper summary: {validation}"
            )

        row = {"unit": tag, "category": unit["category"], "seed": int(unit["seed"]), "environment": unit["environment"]}
        row.update(experiment_b_row(oof.tolist(), predictions))
        exp_a = experiment_a_row(summary, predictions)
        row["exp_a_fpr"] = exp_a["normal_fpr"]
        row["exp_a_tpr"] = exp_a["anomaly_tpr"]
        rows.append(row)

        write_json(
            {
                "unit": tag,
                "oof_scores": [float(v) for v in oof],
                "in_sample_scores": [float(v) for v in in_sample],
                "fold_records": fold_records,
                "validation": validation,
                "fold_split_matches_summary": bool(split_match),
                "experiment_b_row": row,
                "seconds": time.perf_counter() - unit_started,
            },
            output_root / "units" / f"{tag}.json",
        )
        print(f"[exp B] {tag}: oof_max={validation['computed_oof_max']:.6f} "
              f"(summary {validation['summary_oof_max']:.6f}, match={validation['oof_max_match']}) "
              f"thr95={row['threshold']:.6f} FPR={row['normal_fpr']:.4f} TPR={row['anomaly_tpr']:.4f}", flush=True)

    if rows:
        aggregate = macro_aggregate(rows, ["normal_fpr", "anomaly_tpr", "image_auroc"])
        write_csv(rows, output_root / f"exp_b_units_shard{shard_index}of{shard_count}.csv")
        write_json(
            {
                "experiment": "B_oof_x_quantile95",
                "shard": f"{shard_index}/{shard_count}",
                "unit_count": len(rows),
                "macro": aggregate,
                "rows": rows,
                "seconds": time.perf_counter() - started,
            },
            output_root / f"exp_b_summary_shard{shard_index}of{shard_count}.json",
        )
        print(f"[exp B] shard {shard_index}/{shard_count} done: macro FPR={aggregate['normal_fpr_macro']:.4f} "
              f"TPR={aggregate['anomaly_tpr_macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
