"""Experiment A CLI: in-sample maximum + empirical tail over all units.

纯后处理（numpy），只需主表运行的 summary.json 与 predictions.jsonl。
用法：
    python run_exp_a.py --manifest jobs_manifest.json --output-root <dir>
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibration_2x2 import experiment_a_row, in_sample_crosscheck, paper_cell_row  # noqa: E402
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment A: in-sample + empirical tail")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()

    manifest = read_json(args.manifest)
    units = manifest["units"]
    validate_units(units)
    workspace_root = manifest["workspace_root"]
    output_root = Path(args.output_root)
    started = time.perf_counter()

    rows = []
    per_unit_payload = {}
    for unit in units:
        summary = read_json(resolve_path(unit["summary"], workspace_root))
        predictions = read_jsonl(resolve_path(unit["predictions"], workspace_root))
        row = {"unit": unit_tag(unit), "category": unit["category"], "seed": int(unit["seed"]), "environment": unit["environment"]}
        row.update({key: value for key, value in experiment_a_row(summary, predictions).items()})
        paper = paper_cell_row(summary, predictions)
        row["paper_cell_fpr"] = paper["normal_fpr"]
        row["paper_cell_tpr"] = paper["anomaly_tpr"]
        rows.append(row)
        per_unit_payload[unit_tag(unit)] = {
            "experiment_a": row,
            "paper_cell": paper,
            "summary_crosscheck": in_sample_crosscheck(summary),
        }

    aggregate = macro_aggregate(
        rows, ["normal_fpr", "anomaly_tpr", "image_auroc", "paper_cell_fpr", "paper_cell_tpr"]
    )
    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(rows, output_root / "exp_a_units.csv")
    write_json(
        {
            "experiment": "A_insample_x_empirical_tail",
            "description": "threshold = max(in-sample CORAL reference scores); query scores reused from paper run",
            "unit_count": len(rows),
            "macro": aggregate,
            "units": per_unit_payload,
            "seconds": time.perf_counter() - started,
        },
        output_root / "exp_a_summary.json",
    )
    print(f"exp A done: {len(rows)} units; macro FPR={aggregate['normal_fpr_macro']:.4f} TPR={aggregate['anomaly_tpr_macro']:.4f}")


if __name__ == "__main__":
    main()
