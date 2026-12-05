"""RD++ ± RA supplement CLI.

用法：
    python run_rdpp_ra.py --manifest jobs_manifest.json --output-root <dir> \
        [--shard 0/4] [--device cuda:0]

需要 TORCH_HOME 指向离线 torchvision 权重缓存（encoder pretrained=True）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common_sup import (  # noqa: E402
    macro_aggregate,
    read_json,
    unit_tag,
    validate_units,
    write_csv,
    write_json,
)
from rdpp_ra import run_unit  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="RD++ with/without reference alignment (CORAL)")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()

    shard_index, shard_count = (int(part) for part in args.shard.split("/"))
    device = torch.device(args.device)
    manifest = read_json(args.manifest)
    units = [unit for index, unit in enumerate(manifest["units"]) if index % shard_count == shard_index]
    validate_units(units)
    output_root = Path(args.output_root)
    started = time.perf_counter()

    metric_rows = []
    for unit in units:
        result = run_unit(unit, manifest, device)
        tag = unit_tag(unit)
        write_json(result["summary"], output_root / "units" / f"{tag}.json")
        write_csv(result["predictions"], output_root / "units" / f"{tag}_predictions.jsonl".replace(".jsonl", ".csv"))
        for metrics in result["metrics"]:
            metric_rows.append({"unit": tag, "category": unit["category"], "seed": int(unit["seed"]),
                                "environment": unit["environment"], **metrics})
        rdpp_row = next(m for m in result["metrics"] if m["method"] == "rdpp")
        ra_row = next(m for m in result["metrics"] if m["method"] == "rdpp_ra")
        print(f"[rdpp-ra] {tag}: AUROC raw={rdpp_row['image_auroc']:.4f} ra={ra_row['image_auroc']:.4f} "
              f"FPR raw={rdpp_row['normal_fpr']:.3f} ra={ra_row['normal_fpr']:.3f} "
              f"TPR raw={rdpp_row['anomaly_tpr']:.3f} ra={ra_row['anomaly_tpr']:.3f} "
              f"({result['summary']['timing_seconds']['total']:.0f}s)", flush=True)

    if metric_rows:
        per_method = {}
        for method in ("rdpp", "rdpp_ra"):
            method_rows = [row for row in metric_rows if row["method"] == method]
            per_method[method] = macro_aggregate(method_rows, ["normal_fpr", "anomaly_tpr", "image_auroc"])
        write_csv(metric_rows, output_root / f"rdpp_ra_metrics_shard{shard_index}of{shard_count}.csv")
        write_json(
            {
                "experiment": "rdpp_plus_ra",
                "shard": f"{shard_index}/{shard_count}",
                "unit_count": len({row['unit'] for row in metric_rows}),
                "macro_per_method": per_method,
                "rows": metric_rows,
                "seconds": time.perf_counter() - started,
            },
            output_root / f"rdpp_ra_summary_shard{shard_index}of{shard_count}.json",
        )
        for method, aggregate in per_method.items():
            print(f"[rdpp-ra] {method}: macro AUROC={aggregate['image_auroc_macro']:.4f} "
                  f"FPR={aggregate['normal_fpr_macro']:.4f} TPR={aggregate['anomaly_tpr_macro']:.4f}", flush=True)


if __name__ == "__main__":
    main()
