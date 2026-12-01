"""Per-emitter FID measurement for U-Care Stage 4.

Uses the shared FrechetInceptionDistance implementation.  This module owns only
image-population selection: forgotten entities are excluded from both generated
and real populations.  It does not select a competing Inception extractor.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, Iterable, Optional

from vision_unlearning.benchmarks.u_care import configuration as cfg


def prompt_for_style_and_object(style: str, object_name: str) -> str:
    return cfg.answer_set_prompt(style, object_name)


def _is_forgotten_in_prompt(prompt: str, emitter: str) -> bool:
    if cfg.entity_domain(emitter) == "style":
        if emitter == "Seed_Images":
            return True
        return prompt.endswith(f" in {emitter.replace('_', ' ')} style.")
    return prompt.startswith(f"A {emitter} image ")


def _parse_generated_filename(path: Path) -> tuple[Optional[int], Optional[str]]:
    name = path.name
    parts = name.split("_", 2)
    if len(parts) != 3:
        return None, None
    try:
        seed = int(parts[1])
    except ValueError:
        return None, None
    prompt = parts[2]
    if prompt.endswith(".png"):
        prompt = prompt[:-4]
    elif prompt.endswith(".jpg"):
        prompt = prompt[:-4]
    return seed, prompt


def list_selected_generated(answer_set: Path, emitter: str, seed: Optional[int] = None) -> list[Path]:
    selected: list[Path] = []
    if not answer_set.is_dir():
        raise FileNotFoundError(answer_set)
    for path in sorted(answer_set.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        parsed_seed, prompt = _parse_generated_filename(path)
        if parsed_seed is None or prompt is None:
            continue
        if seed is not None and parsed_seed != seed:
            continue
        if not _is_forgotten_in_prompt(prompt, emitter):
            selected.append(path)
    return selected


def list_selected_real(reference_root: Path, emitter: str) -> list[Path]:
    """Select the five legacy reference JPGs for each allowed theme/object pair."""
    if not reference_root.is_dir():
        raise FileNotFoundError(reference_root)
    selected: list[Path] = []
    for style in cfg.STYLE_ENTITIES:
        if cfg.entity_domain(emitter) == "style" and style == emitter:
            continue
        for object_name in cfg.OBJECT_ENTITIES:
            if cfg.entity_domain(emitter) == "object" and object_name == emitter:
                continue
            pair = reference_root / style / object_name
            if pair.is_dir():
                selected.extend(sorted(path for path in pair.glob("*.jpg") if path.is_file())[:5])
    if not selected:
        raise FileNotFoundError(
            f"No folder-structured real reference images found under {reference_root} "
            f"for emitter {emitter}"
        )
    return selected


def _flatten_links(files: Iterable[Path], temporary_root: Path) -> Path:
    flatten = temporary_root
    flatten.mkdir(parents=True, exist_ok=True)
    for index, source in enumerate(files):
        target = flatten / f"{index:06d}{source.suffix.lower()}"
        os.symlink(source.resolve(), target)
    return flatten


def measure_one_population(real_files: list[Path], generated_files: list[Path], tmp: Path) -> float:
    from vision_unlearning.metrics.fid import FrechetInceptionDistance

    real_dir = _flatten_links(real_files, tmp / "real")
    gen_dir = _flatten_links(generated_files, tmp / "generated")
    return float(FrechetInceptionDistance(real_imgs_path=str(real_dir), gen_imgs_path=str(gen_dir)).score()["FID"])


def measure_emitter_fid(answer_set: Path, reference_root: Path, emitter: str, seeds: list[int], tolerance: float) -> Dict[str, object]:
    real_files = list_selected_real(reference_root, emitter)
    seed_values: Dict[int, float] = {}
    combined_generated: list[Path] = []

    with tempfile.TemporaryDirectory(prefix="u_care_fid_") as tmp_name:
        tmp = Path(tmp_name)
        for seed in seeds:
            generated = list_selected_generated(answer_set, emitter, seed)
            seed_values[seed] = measure_one_population(real_files, generated, tmp / f"seed_{seed}")
            combined_generated.extend(generated)
        combined = measure_one_population(real_files, combined_generated, tmp / "combined")

    averaging = sum(seed_values.values()) / len(seed_values)
    difference = abs(combined - cfg.PUBLISHED_UCE_FID)
    return {
        "method": "uce",
        "emitter": emitter,
        "combining_5_seeds": combined,
        "averaging_5_seeds": averaging,
        "seed_values": seed_values,
        "protocol_version": cfg.FID_PROTOCOL_VERSION,
        "published_comparison_value": cfg.PUBLISHED_UCE_FID,
        "absolute_tolerance": tolerance,
        "published_difference_combined": difference,
        "within_published_tolerance": difference <= tolerance,
        "real_image_count": len(real_files),
        "generated_image_count_combined": len(combined_generated),
        "generated_image_count_per_seed": {seed: len(list_selected_generated(answer_set, emitter, seed)) for seed in seeds},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer-set-root", required=True, help="Root containing generated_{emitter}_uce_sd_style50 folders")
    parser.add_argument("--reference-root", required=True, help="Folder-structured real dataset root/theme/object/index.jpg")
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=["uce"], default="uce")
    parser.add_argument("--emitter", action="append", dest="emitters", choices=cfg.UNLEARNABLE_ENTITIES)
    parser.add_argument("--seed", type=int, nargs="+", default=cfg.ANSWER_SET_SEEDS)
    parser.add_argument("--fid-tolerance", type=float, default=cfg.FID_ABSOLUTE_TOLERANCE)
    args = parser.parse_args()

    emitters = args.emitters or cfg.UNLEARNABLE_ENTITIES
    output: Dict[str, Dict[str, object]] = {}
    answer_root = Path(args.answer_set_root)
    reference_root = Path(args.reference_root)
    for emitter in emitters:
        answer_set = answer_root / f"generated_{emitter}_{args.method}_sd_style50"
        output[emitter] = measure_emitter_fid(answer_set, reference_root, emitter, args.seed, args.fid_tolerance)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
