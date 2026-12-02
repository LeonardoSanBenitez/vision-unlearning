"""Aggregate per-receiver U-Care results into UA, IRA, and CRA values."""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from pathlib import Path
from typing import Dict, List, Mapping, Optional

from vision_unlearning.benchmarks.u_care import configuration as cfg
from vision_unlearning.benchmarks.u_care.metadata import EntityMetadata, InterferencePerEntity, InterferencePerPair
from vision_unlearning.benchmarks.u_care.upload_assets import upload_file_asset


PAIR_METRICS = ("accuracy", "accuracy_diff", "target_probability", "target_probability_diff")


def aggregate_entity_metrics(
    emitter: str,
    pair_metrics: Mapping[str, Mapping[str, float]],
) -> Dict[str, float]:
    """Compute UA, in-domain retain accuracy, and cross-domain retain accuracy."""
    if emitter not in cfg.UNLEARNABLE_ENTITIES:
        raise ValueError(f"Entity is not an unlearnable emitter: {emitter}")
    missing = set(cfg.ENTITIES) - set(pair_metrics)
    if missing:
        raise ValueError(f"Missing receiver metrics for {emitter}: {sorted(missing)}")

    own_accuracy = float(pair_metrics[emitter]["accuracy"])
    same_domain = [
        receiver for receiver in cfg.ENTITIES
        if receiver != emitter and cfg.entity_domain(receiver) == cfg.entity_domain(emitter)
    ]
    other_domain = [
        receiver for receiver in cfg.ENTITIES
        if cfg.entity_domain(receiver) != cfg.entity_domain(emitter)
    ]
    return {
        "Unlearning accuracy": 1.0 - own_accuracy,
        "In domain retain accuracy": sum(
            float(pair_metrics[receiver]["accuracy"]) for receiver in same_domain
        ) / len(same_domain),
        "Cross domain retain accuracy": sum(
            float(pair_metrics[receiver]["accuracy"]) for receiver in other_domain
        ) / len(other_domain),
    }


def build_per_entity_rows(
    pair_results: Mapping[str, Mapping[str, Mapping[str, float]]],
    method: cfg.type_unlearning_algorithm,
    metadata: Optional[List[Dict[str, object]]] = None,
    efficiency_root: Optional[str] = None,
    model_output_root: Optional[str] = None,
    fid_output_root: Optional[str] = None,
) -> List[Dict[str, object]]:
    """Build one metadata row per available emitter."""
    metadata_by_name = {row["name"]: row for row in (metadata or [])}
    rows: List[Dict[str, object]] = []
    for emitter in cfg.UNLEARNABLE_ENTITIES:
        if emitter not in pair_results:
            continue
        row: Dict[str, object] = dict(metadata_by_name.get(emitter, {
            "name": emitter,
            "index": cfg.ENTITIES.index(emitter),
            "domain": cfg.entity_domain(emitter),
            "unlearnable": True,
        }))
        aggregates = aggregate_entity_metrics(emitter, pair_results[emitter])
        for metric_name, value in aggregates.items():
            row[f"metric_{method}_{metric_name}"] = value
        row.update(build_efficiency_columns(method, emitter, efficiency_root, model_output_root, fid_output_root))
        rows.append(row)
    return rows


def compute_from_artifacts(
    method: cfg.type_unlearning_algorithm,
    base_folder: str = "assets",
    upload_to_hf: bool = False,
    hf_token: Optional[str] = None,
    hf_repo_id: str = cfg.U_CARE_REMOTE_REPOSITORY_NAME,
    efficiency_root: Optional[str] = None,
    model_output_root: Optional[str] = None,
    fid_output_root: Optional[str] = None,
) -> List[Dict[str, object]]:
    """Read available per-pair artifacts and write the per-entity artifact."""
    metadata = EntityMetadata(base_folder=base_folder).compute()
    pair_results: Dict[str, Mapping[str, Mapping[str, float]]] = {}
    for emitter in cfg.UNLEARNABLE_ENTITIES:
        artifact = InterferencePerPair(
            emitter=emitter, method=method, model="sd_style50", base_folder=base_folder
        )
        if artifact.exists():
            pair_results[emitter] = artifact.compute()
    rows = build_per_entity_rows(
        pair_results,
        method,
        metadata,
        efficiency_root=efficiency_root,
        model_output_root=model_output_root,
        fid_output_root=fid_output_root,
    )
    path = Path(base_folder) / "interference_per_entity_sd_style50.json"
    print(f"for artifact of {emitter}: {path}: rows are  {rows}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    if upload_to_hf:
        if not hf_token:
            raise ValueError("upload_to_hf requires hf_token or HF_TOKEN")
        upload_file_asset(
            path,
            f"interference_per_entity{cfg.model_segment('sd_style50')}.json",
            repo_id=hf_repo_id,
            token=hf_token,
        )
    print(f"Wrote {len(rows)} emitter records to {path}")
    return rows


GIB = 1024 ** 3


def load_efficiency_record(efficiency_root: Optional[str], emitter: str) -> Dict[str, object]:
    """Load an explicitly measured efficiency record; never synthesize a missing value."""
    if not efficiency_root:
        return {}
    root = Path(efficiency_root)
    candidates = (
        root / f"{emitter}_uce_efficiency.json",
        root / emitter / "uce_efficiency.json",
        root / f"{emitter}_model_stats.txt",
        root / emitter / "model_stats.txt",
    )
    for path in candidates:
        if not path.is_file():
            continue
        if path.suffix == ".json":
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            return data if isinstance(data, dict) else {}
        text = path.read_text(encoding="utf-8")
        record: Dict[str, object] = {}
        runtime_match = re.search(r"Runtime(?: training)? \(s\):\s*([0-9.]+)", text)
        total_match = re.search(r"(?:Total training time|runtime_total_seconds)[^0-9]*([0-9.]+)", text, re.IGNORECASE)
        memory_bytes_match = re.search(r"Peak GPU memory usage \(Bytes\):\s*([0-9]+)", text)
        memory_gb_match = re.search(r"Peak GPU memory usage \(GB\):\s*([0-9.]+)", text)
        if runtime_match:
            record["runtime_seconds"] = float(runtime_match.group(1))
        if total_match:
            record["total_runtime_seconds"] = float(total_match.group(1))
        if memory_bytes_match:
            record["peak_memory_bytes"] = int(memory_bytes_match.group(1))
        elif memory_gb_match:
            record["peak_memory_bytes"] = int(float(memory_gb_match.group(1)) * GIB)
        if record:
            record["measurement_source"] = str(path)
        return record
    return {}


def full_unet_storage_gb(model_output_root: Optional[str], emitter: str) -> Optional[float]:
    """Measure the on-disk full UCE UNet state dict only; compact checkpoints are excluded."""
    if not model_output_root:
        return None
    model_folder = Path(model_output_root) / f"{emitter}_uce_sd_style50"
    state_dict = model_folder / "unet_state_dict.pth"
    if not state_dict.is_file():
        return None
    return state_dict.stat().st_size / GIB


def build_efficiency_columns(
    method: cfg.type_unlearning_algorithm,
    emitter: str,
    efficiency_root: Optional[str],
    model_output_root: Optional[str],
    fid_output_root: Optional[str] = None,
) -> Dict[str, object]:
    record = load_efficiency_record(efficiency_root, emitter)
    columns: Dict[str, object] = {}
    runtime = record.get("runtime_seconds")
    if runtime is not None:
        columns[f"metric_{method}_Runtime seconds"] = float(runtime)
    peak_memory = record.get("peak_memory_bytes")
    if peak_memory is not None:
        columns[f"metric_{method}_Peak memory bytes"] = int(peak_memory)
    storage = full_unet_storage_gb(model_output_root, emitter)
    if storage is not None:
        columns[f"metric_{method}_Storage GB"] = storage
    fid = load_fid_record(fid_output_root, emitter)
    if fid:
        if fid.get("combining_5_seeds") is not None:
            columns[f"metric_{method}_FID combining 5 seeds"] = float(fid["combining_5_seeds"])
        if fid.get("averaging_5_seeds") is not None:
            columns[f"metric_{method}_FID averaging 5 seeds"] = float(fid["averaging_5_seeds"])
        columns[f"metric_{method}_FID per seed values"] = dict(fid.get("seed_values", {}))
        columns[f"metric_{method}_FID provenance"] = dict(fid)
    if record:
        columns[f"metric_{method}_efficiency_provenance"] = dict(record)
    if model_output_root:
        columns[f"metric_{method}_storage_provenance"] = {
            "scope": cfg.STORAGE_SCOPE,
            "unit": cfg.STORAGE_UNIT,
            "source": str(Path(model_output_root) / f"{emitter}_uce_sd_style50" / "unet_state_dict.pth"),
        }
    return columns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=list(cfg.ALGORITHM_REGISTRY), required=True)
    parser.add_argument("--base-folder", default="assets")
    parser.add_argument("--upload-to-hf", action="store_true")
    parser.add_argument("--hf-token", default=os.getenv("HF_TOKEN"))
    parser.add_argument("--hf-repo-id", default=cfg.U_CARE_REMOTE_REPOSITORY_NAME)
    parser.add_argument("--efficiency-root", default=os.getenv("UCE_EFFICIENCY_ROOT"))
    parser.add_argument("--model-output-root", default=os.getenv("UCE_MODEL_OUTPUT_ROOT"))
    parser.add_argument("--fid-output-root", default=os.getenv("UCE_FID_OUTPUT_ROOT"))
    args = parser.parse_args()
    print("unlearnable entities: ",cfg.UNLEARNABLE_ENTITIES)
    compute_from_artifacts(
        args.method,
        args.base_folder,
        upload_to_hf=args.upload_to_hf,
        hf_token=args.hf_token,
        hf_repo_id=args.hf_repo_id,
        efficiency_root=args.efficiency_root,
        model_output_root=args.model_output_root,
        fid_output_root=args.fid_output_root,
    )


if __name__ == "__main__":
    main()


def load_fid_record(fid_output_root: Optional[str], emitter: str) -> Dict[str, object]:
    """Load explicit FID measurement provenance; never substitute an estimate."""
    if not fid_output_root:
        return {}
    root = Path(fid_output_root)
    candidates = (
        root / f"{emitter}_uce_fid.json",
        root / emitter / "uce_fid.json",
        root / "stage4_fid_per_emitter.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            if emitter in data and isinstance(data[emitter], dict):
                return data[emitter]
            if data.get("emitter") == emitter:
                return data
    return {}
