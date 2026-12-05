"""16/20 transform diagnosis CLI.

用法：
    python run_diag_16_20.py --manifest jobs_manifest.json --output-root <dir> \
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
from transform_diagnosis import diagnosis_core, run_unit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="16/20 transform mismatch diagnosis")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()

    shard_index, shard_count = (int(part) for part in args.shard.split("/"))
    device = torch.device(args.device)
    manifest = read_json(args.manifest)
    units = [unit for index, unit in enumerate(validate_and_return(manifest["units"])) if index % shard_count == shard_index]
    output_root = Path(args.output_root)
    started = time.perf_counter()

    rows = []
    for unit in units:
        result = run_unit(unit, manifest, device)
        row = {
            "unit": result["unit"],
            "category": result["category"],
            "seed": result["seed"],
            "environment": result["environment"],
            "rel_frobenius_mean": float(np.mean(result["transform_rel_frobenius_per_fold"])),
            "rel_frobenius_max": float(np.max(result["transform_rel_frobenius_per_fold"])),
            "shift_mean": result["shift_mean_of_fold_means"],
            "shift_abs_p95_max": result["shift_abs_p95_of_p95"],
            "fpr_t20_queries": result["fpr"]["t20_queries"],
            "fpr_t16_mean_of_folds": result["fpr"]["t16_queries_mean_of_folds"],
            "fpr_t16_per_fold_min": float(np.min(result["fpr"]["t16_queries_per_fold"])),
            "fpr_t16_per_fold_max": float(np.max(result["fpr"]["t16_queries_per_fold"])),
            "fpr_delta_t16_minus_t20": result["fpr"]["delta_t16_minus_t20"],
            "fpr_t20_at_oof95": result["fpr"]["t20_at_oof95"],
            "fpr_t16_at_oof95": result["fpr"]["t16_at_oof95"],
            "query_count": result["query_count"],
            "fold_split_matches_summary": result["fold_split_matches_summary"],
            "seconds": result["seconds_total"],
        }
        rows.append(row)
        write_json(result, output_root / "units" / f"{result['unit']}.json")
        print(f"[diag] {result['unit']}: relFro={row['rel_frobenius_mean']:.4f} "
              f"shift_p95={row['shift_abs_p95_max']:.4f} FPR(T20)={row['fpr_t20_queries']:.3f} "
              f"FPR(T16)={row['fpr_t16_mean_of_folds']:.3f} folds_match={row['fold_split_matches_summary']}", flush=True)

    if rows:
        aggregate = macro_aggregate(
            rows,
            ["rel_frobenius_mean", "shift_abs_p95_max", "fpr_t20_queries", "fpr_t16_mean_of_folds"],
        )
        write_csv(rows, output_root / f"diag_units_shard{shard_index}of{shard_count}.csv")
        write_json(
            {
                "experiment": "transform_16_vs_20_diagnosis",
                "shard": f"{shard_index}/{shard_count}",
                "unit_count": len(rows),
                "macro": aggregate,
                "rows": rows,
                "seconds": time.perf_counter() - started,
            },
            output_root / f"diag_summary_shard{shard_index}of{shard_count}.json",
        )
        print(f"[diag] shard {shard_index}/{shard_count} done", flush=True)


def validate_and_return(units):
    from common_sup import validate_units

    validate_units(units)
    return units


if __name__ == "__main__":
    main()
