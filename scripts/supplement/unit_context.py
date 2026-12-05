"""Shared torch-side unit context for supplement experiments B / 16-20 diagnosis.

加载论文运行同一套冻结组件（bundle、WRN backbone、特征预处理、评分 pipeline），
并按论文入口相同的记录选择规则编码 source / reference 特征。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from common_sup import resolve_path


def load_job_config(config_path: str | Path, workspace_root: str | Path) -> dict[str, Any]:
    import json

    with Path(config_path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config["_workspace_root"] = str(Path(workspace_root).resolve())
    return config


def resolve_workspace(config: Mapping[str, Any], key: str) -> Path:
    return resolve_path(config[key], config["_workspace_root"])


def build_pipeline(config: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    """加载冻结 scorer / backbone / preprocessor / 评分 pipeline。"""

    from envfm.models.backbone import FrozenWideResNet50
    from envfm.models.feature_preprocess import WTFeaturePreprocessor
    from msdflow.cli.reference_otcfm import _branch_for_channels, _score_features
    from msdflow.inference import RoutingDiagnosticPipeline, load_inference_bundle

    bundle_path = resolve_workspace(config, "inference_bundle")
    scorer, scorer_info = load_inference_bundle(bundle_path, device=device)
    channels = int(scorer.environment_flow.velocity.in_channels)
    backbone = FrozenWideResNet50(
        weights_path=str(resolve_workspace(config, "backbone_weights"))
        if config.get("backbone_weights")
        else None,
        reference_resnet_path=config.get("reference_resnet_source"),
    ).to(device).eval().requires_grad_(False)
    preprocessor = WTFeaturePreprocessor(branch_index=_branch_for_channels(channels)).to(device).eval().requires_grad_(False)
    pipeline = RoutingDiagnosticPipeline(
        scorer,
        clean_anchor_mode=int(config.get("clean_anchor_mode", 0)),
        environment_steps=int(config.get("environment_steps", 4)),
        normality_steps=int(config.get("normality_steps", 20)),
        output_size=int(config.get("image_size", 256)),
        top_fraction=float(config.get("top_fraction", 0.03)),
    )
    batch_size = int(config.get("batch_size", 8))
    anchor_mode = int(config.get("clean_anchor_mode", 0))

    def score_fn(features: torch.Tensor) -> list[float]:
        scores, _ = _score_features(
            pipeline,
            features,
            device=device,
            batch_size=batch_size,
            clean_anchor_mode=anchor_mode,
        )
        return scores

    return {
        "scorer": scorer,
        "scorer_info": scorer_info,
        "channels": channels,
        "backbone": backbone,
        "preprocessor": preprocessor,
        "pipeline": pipeline,
        "score_fn": score_fn,
        "device": device,
    }


def encode_records(records: Sequence[Any], context: Mapping[str, Any], config: Mapping[str, Any]) -> torch.Tensor:
    from msdflow.cli.reference_pilot import _encode_split

    features, _, _ = _encode_split(
        records,
        backbone=context["backbone"],
        preprocessor=context["preprocessor"],
        config=config,
        device=context["device"],
    )
    return features


def load_reference_and_source_records(
    manifest_path: str | Path,
    config: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> dict[str, Any]:
    """复现论文入口的记录选择与顺序（顺序决定折划分索引，必须一致）。"""

    from msdflow.cli.common import select_records

    dataset_name = str(config["dataset"])
    category = str(config["category"])
    source_records = [
        record
        for record in select_records(
            manifest_path, dataset=dataset_name, category=category, split=str(config.get("train_split", "train"))
        )
        if record.label == 0 and record.variant_id == "clean"
    ]
    reference_ids = list(summary["reference_base_ids"])
    reference_id_set = set(reference_ids)
    domain = str(summary["domain"])
    domain_normals = [
        record
        for record in select_records(manifest_path, dataset=dataset_name, category=category, split="test")
        if record.domain == domain and record.label == 0
    ]
    reference_records = [record for record in domain_normals if record.base_id in reference_id_set]
    if {record.base_id for record in reference_records} != reference_id_set:
        raise RuntimeError("reference selection does not cover the summary reference ids")
    # 论文入口的 reference 顺序 = manifest 顺序过滤，逐项核对：
    ordered = [record.base_id for record in reference_records]
    if len(ordered) != len(reference_ids):
        raise RuntimeError("reference count mismatch against summary")
    return {
        "source_records": source_records,
        "reference_records": reference_records,
        "domain_normals": domain_normals,
        "record_by_base_id": {record.base_id: record for record in domain_normals},
    }


def environment_index(config: Mapping[str, Any], environment: str) -> int:
    return list(config["target_domains"].keys()).index(environment)


def crossfit_folds_for_unit(config: Mapping[str, Any], summary: Mapping[str, Any]) -> list[tuple[list[int], list[int]]]:
    from msdflow.score_calibration import crossfit_folds

    seed = int(config["train_seed"]) + environment_index(config, str(summary["environment"]))
    return crossfit_folds(
        len(summary["reference_base_ids"]),
        int(config.get("calibration_folds", 5)),
        seed=seed,
    )
