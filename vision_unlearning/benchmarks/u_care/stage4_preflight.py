"""Read-only completeness and consistency preflight for U-Care Stage 4."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from vision_unlearning.benchmarks.u_care import configuration as cfg


PAIR_METRICS = ("accuracy", "accuracy_diff", "target_probability", "target_probability_diff")


def _load_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def aggregate_entity_metrics(emitter: str, pair_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Recompute UA, IRA, and CRA from one emitter's complete pair row."""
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
        "In domain retain accuracy": sum(float(pair_metrics[r]["accuracy"]) for r in same_domain) / len(same_domain),
        "Cross domain retain accuracy": sum(float(pair_metrics[r]["accuracy"]) for r in other_domain) / len(other_domain),
    }


def count_answer_set_images(folder: Optional[Path], prefix: str) -> Optional[int]:
    if folder is None or not folder.is_dir():
        return None
    return sum(1 for path in folder.iterdir() if path.is_file() and path.name.startswith(prefix + "_") and path.suffix.lower() in {".png", ".jpg", ".jpeg"})


def preflight_stage4(base_folder: str, dataset_root: Optional[str] = None, method: str = "uce", tolerance: float = 1e-6, check_answer_sets: bool = True) -> Dict[str, object]:
    """Inspect existing Stage 4 artifacts without writing or correcting them."""
    root = Path(base_folder)
    dataset = Path(dataset_root) if dataset_root is not None else root / "datasets"
    issues: List[str] = []

    metadata_path = root / "metadata_filtered.json"
    baseline_path = root / "accuracies_original.json"
    entity_path = root / "interference_per_entity_sd_style50.json"

    for path in (metadata_path, baseline_path, entity_path):
        if not path.is_file():
            issues.append(f"missing required file: {path}")

    metadata: List[Dict[str, object]] = []
    if metadata_path.is_file():
        metadata_obj = _load_json(metadata_path)
        if not isinstance(metadata_obj, list) or len(metadata_obj) != 71:
            issues.append(f"metadata_filtered.json must contain 71 rows; found {len(metadata_obj) if isinstance(metadata_obj, list) else 'non-list'}")
        else:
            metadata = metadata_obj
            names = [row.get("name") for row in metadata]
            if names != cfg.ENTITIES:
                issues.append("metadata_filtered.json entity order/names do not match configuration ENTITIES")

    baseline: Dict[str, Dict[str, float]] = {}
    if baseline_path.is_file():
        baseline_obj = _load_json(baseline_path)
        if not isinstance(baseline_obj, dict) or set(baseline_obj) != set(cfg.ENTITIES):
            issues.append("accuracies_original.json must contain exactly 71 configured receiver keys")
        else:
            baseline = baseline_obj

    pair_files: Dict[str, Dict[str, Dict[str, float]]] = {}
    missing_emitters: List[str] = []
    extra_pair_files = sorted(path.name for path in root.glob(f"interferences_caused_by_*_{method}_sd_style50.json"))
    expected_pair_names = {f"interferences_caused_by_{emitter}_{method}_sd_style50.json" for emitter in cfg.UNLEARNABLE_ENTITIES}
    extra_pair_names = set(extra_pair_files) - expected_pair_names
    if extra_pair_names:
        issues.append(f"unexpected pair artifact files: {sorted(extra_pair_names)}")

    for emitter in cfg.UNLEARNABLE_ENTITIES:
        path = root / f"interferences_caused_by_{emitter}_{method}_sd_style50.json"
        if not path.is_file():
            missing_emitters.append(emitter)
            continue
        obj = _load_json(path)
        if not isinstance(obj, dict) or set(obj) != set(cfg.ENTITIES):
            issues.append(f"{path.name} must contain exactly 71 receiver keys")
            continue
        bad_metrics: List[str] = []
        for receiver, metrics in obj.items():
            if not isinstance(metrics, dict):
                bad_metrics.append(f"{receiver}:non-object")
                continue
            missing_metrics = set(PAIR_METRICS) - set(metrics)
            if missing_metrics:
                bad_metrics.append(f"{receiver}:missing={sorted(missing_metrics)}")
        if bad_metrics:
            issues.append(f"{path.name} metric fields invalid: {bad_metrics}")
            continue
        pair_files[emitter] = obj

    if missing_emitters:
        issues.append(f"missing per-emitter pair artifacts ({len(missing_emitters)}): {missing_emitters}")

    entity_rows: List[Dict[str, object]] = []
    if entity_path.is_file():
        entity_obj = _load_json(entity_path)
        if not isinstance(entity_obj, list):
            issues.append("interference_per_entity_sd_style50.json must contain a JSON list")
        else:
            entity_rows = entity_obj
            names = [row.get("name") for row in entity_rows]
            missing_rows = sorted(set(cfg.UNLEARNABLE_ENTITIES) - set(names))
            extra_rows = sorted(set(names) - set(cfg.UNLEARNABLE_ENTITIES))
            if missing_rows:
                issues.append(f"per-entity rows missing emitters: {missing_rows}")
            if extra_rows:
                issues.append(f"per-entity rows contain extra emitters: {extra_rows}")

            for emitter in cfg.UNLEARNABLE_ENTITIES:
                row = next((item for item in entity_rows if item.get("name") == emitter), None)
                pair = pair_files.get(emitter)
                if row is None or pair is None:
                    continue
                expected = aggregate_entity_metrics(emitter, pair)
                for metric_name, expected_value in expected.items():
                    column = f"metric_{method}_{metric_name}"
                    if column not in row:
                        issues.append(f"per-entity row {emitter} missing {column}")
                        continue
                    actual = float(row[column])
                    if abs(actual - expected_value) > tolerance:
                        issues.append(f"per-entity mismatch {emitter} {column}: actual={actual}, recomputed={expected_value}")

    answer_set_status: Dict[str, Optional[int]] = {}
    if check_answer_sets:
        baseline_folder = dataset / "generated_baseline_sd_style50"
        answer_set_status["baseline"] = count_answer_set_images(baseline_folder, "off")
        if answer_set_status["baseline"] is None:
            issues.append("missing baseline five-seed answer-set folder")
        elif answer_set_status["baseline"] != 5100:
            issues.append(f"baseline answer-set folder does not contain 5,100 images: {answer_set_status['baseline']}")

        missing_answer_sets: List[str] = []
        wrong_answer_set_counts: Dict[str, int] = {}
        for emitter in cfg.UNLEARNABLE_ENTITIES:
            folder = dataset / f"generated_{emitter}_{method}_sd_style50"
            count = count_answer_set_images(folder, "on")
            answer_set_status[emitter] = count
            if count is None:
                missing_answer_sets.append(emitter)
            elif count != 5100:
                wrong_answer_set_counts[emitter] = count
        if missing_answer_sets:
            issues.append(f"missing five-seed answer-set folders ({len(missing_answer_sets)}): {missing_answer_sets}")
        if wrong_answer_set_counts:
            issues.append(f"answer-set folders not containing 5,100 images: {wrong_answer_set_counts}")

    baseline_summary: Dict[str, float] = {}
    if baseline:
        style_values = [float(baseline[name]["accuracy"]) for name in cfg.STYLE_ENTITIES]
        unlearnable_style_values = [float(baseline[name]["accuracy"]) for name in cfg.UNLEARNABLE_ENTITIES if cfg.entity_domain(name) == "style"]
        baseline_summary = {
            "all_51_style_receivers_mean": sum(style_values) / len(style_values),
            "50_unlearnable_styles_mean": sum(unlearnable_style_values) / len(unlearnable_style_values),
            "seed_images_accuracy": float(baseline["Seed_Images"]["accuracy"]),
        }

    return {
        "ok": not issues,
        "method": method,
        "base_folder": str(root),
        "dataset_root": str(dataset),
        "seeds": list(cfg.ANSWER_SET_SEEDS),
        "expected_emitters": len(cfg.UNLEARNABLE_ENTITIES),
        "present_emitters": len(cfg.UNLEARNABLE_ENTITIES) - len(missing_emitters),
        "expected_receivers": len(cfg.ENTITIES),
        "missing_emitters": missing_emitters,
        "answer_set_status": answer_set_status,
        "baseline_summary": baseline_summary,
        "issues": issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-folder", required=True)
    parser.add_argument("--dataset-root")
    parser.add_argument("--method", default="uce")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--skip-answer-set-check", action="store_true")
    parser.add_argument("--json", action="store_true", dest="json_output")
    args = parser.parse_args()

    report = preflight_stage4(
        base_folder=args.base_folder,
        dataset_root=args.dataset_root,
        method=args.method,
        tolerance=args.tolerance,
        check_answer_sets=not args.skip_answer_set_check,
    )
    if args.json_output:
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
