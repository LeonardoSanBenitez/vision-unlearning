"""Run the original UnlearnCanvas UCE script for one emitter."""
from __future__ import annotations

import argparse
import os
import json
import time
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import List, Optional

from vision_unlearning.benchmarks.u_care import configuration as cfg
from vision_unlearning.benchmarks.u_care.upload_assets import upload_file_asset


def build_uce_command(
    upstream_script: str,
    checkpoint: str,
    emitter: str,
    output_folder: str,
    erase_scale: float,
    lamb: float,
    guided_concept: str,
    python_executable: str = sys.executable,
) -> List[str]:
    """Build the upstream command without changing its UCE implementation."""
    return [
        python_executable,
        upstream_script,
        "--ckpt",
        checkpoint,
        "--theme",
        emitter,
        "--output_dir",
        output_folder,
        "--erase_scale",
        str(erase_scale),
        "--lamb",
        str(lamb),
        "--guided_concepts",
        guided_concept,
        "--add_prompts",
    ]


def _find_upstream_output(output_folder: Path, emitter: str) -> Path:
    """Find the state-dict file written by train_erase.py."""
    emitter_output = output_folder / emitter
    if emitter_output.is_file():
        return emitter_output
    candidates = sorted(
        path for path in output_folder.glob(f"{emitter}*") if path.is_file()
    )
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(
        f"UCE completed but no unique output file was found under {output_folder} "
        f"for emitter {emitter!r}."
    )


def run_uce(
    emitter: str,
    checkpoint: str,
    upstream_script: str,
    output_folder: str,
    python_executable: str = sys.executable,
    working_directory: Optional[str] = None,
    dry_run: bool = False,
) -> Path:
    """Run upstream UCE and return its emitter-specific state-dict path."""
    if emitter not in cfg.UNLEARNABLE_ENTITIES:
        raise ValueError(f"Entity is not an unlearnable emitter: {emitter}")
    if not Path(checkpoint).exists():
        raise FileNotFoundError(f"Base checkpoint not found: {checkpoint}")
    if not Path(upstream_script).exists():
        raise FileNotFoundError(f"Upstream UCE script not found: {upstream_script}")

    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    domain = cfg.entity_domain(emitter)
    settings = cfg.UNLEARNING_CONFIGURATION.get("uce", {}).get(domain)
    if settings is None:
        raise ValueError(f"No UCE configuration is defined for domain {domain!r}")

    command = build_uce_command(
        upstream_script=upstream_script,
        checkpoint=checkpoint,
        emitter=emitter,
        output_folder=str(output_path),
        erase_scale=settings.erase_scale,
        lamb=settings.lamb,
        guided_concept=settings.guided_concept,
        python_executable=python_executable,
    )
    print("Running:", " ".join(command))
    if dry_run:
        return output_path / emitter

    environment = os.environ.copy()
    if working_directory:
        upstream_workdir = str(Path(working_directory).resolve())
        python_paths = environment.get("PYTHONPATH", "").split(os.pathsep)
        if upstream_workdir not in python_paths:
            environment["PYTHONPATH"] = os.pathsep.join(
                [upstream_workdir, *filter(None, python_paths)]
            )

    stop_event = threading.Event()
    memory_samples: list[int] = []

    def poll_memory() -> None:
        memory_samples.extend(sample_peak_gpu_memory_mib(stop_event))

    poll_thread = threading.Thread(target=poll_memory, daemon=True)
    poll_thread.start()
    started = time.perf_counter()
    subprocess.run(
        command,
        cwd=working_directory,
        check=True,
        env=environment,
    )
    elapsed = time.perf_counter() - started
    stop_event.set()
    poll_thread.join(timeout=2.0)

    efficiency_record: dict[str, object] = {
        "runtime_seconds": elapsed,
        "measurement_source": "pipeline_03_unlearn_model subprocess wall clock",
        "method": "uce",
        "emitter": emitter,
    }
    peak_memory = os.getenv("UCE_PEAK_MEMORY_BYTES")
    if memory_samples:
        peak_memory_mib = max(memory_samples)
        efficiency_record["peak_memory_mib"] = peak_memory_mib
        efficiency_record["memory_sample_count"] = len(memory_samples)
        if peak_memory is None:
            peak_memory = str(peak_memory_mib * 1024 * 1024)
            efficiency_record["peak_memory_source"] = "nvidia-smi polling during subprocess"
    if peak_memory:
        efficiency_record["peak_memory_bytes"] = int(peak_memory)
        if os.getenv("UCE_PEAK_MEMORY_SOURCE"):
            efficiency_record["peak_memory_source"] = os.getenv("UCE_PEAK_MEMORY_SOURCE")
        elif not memory_samples:
            efficiency_record["peak_memory_source"] = "external measurement"
    efficiency_path = output_path / f"{emitter}_uce_efficiency.json"
    with efficiency_path.open("w", encoding="utf-8") as handle:
        json.dump(efficiency_record, handle, indent=2)
    return _find_upstream_output(output_path, emitter)


def materialize_expected_model_path(state_dict_path: str, expected_folder: str) -> Path:
    """Copy the upstream state dict into the stable u-care model artifact folder."""
    source = Path(state_dict_path)
    destination = Path(expected_folder)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "unet_state_dict.pth"
    shutil.copy2(source, target)
    return target


def sample_peak_gpu_memory_mib(stop_event: threading.Event) -> list[int]:
    """Best-effort nvidia-smi polling; an unavailable tool produces an empty list."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return []
    observed: list[int] = []
    while not stop_event.is_set():
        try:
            completed = subprocess.run(
                [nvidia_smi, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=False,
            )
            values = [int(line.strip()) for line in completed.stdout.splitlines() if line.strip().isdigit()]
            observed.extend(values)
        except (OSError, ValueError):
            pass
        stop_event.wait(0.25)
    return observed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emitter", required=True, choices=cfg.UNLEARNABLE_ENTITIES)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--upstream-script", required=True)
    parser.add_argument("--output-folder", default="assets/models/uce_upstream")
    parser.add_argument("--expected-model-folder")
    parser.add_argument("--python-executable", default=sys.executable)
    parser.add_argument("--working-directory")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing expected model state dict.",
    )
    parser.add_argument("--upload-to-hf", action="store_true")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--hf-repo-id", default=cfg.U_CARE_REMOTE_REPOSITORY_NAME)
    args = parser.parse_args()

    if not args.dry_run and args.expected_model_folder:
        expected_state_dict = Path(args.expected_model_folder) / "unet_state_dict.pth"
        if expected_state_dict.exists() and not args.overwrite:
            parser.error(
                f"Model state dict already exists: {expected_state_dict}. "
                "Pass --overwrite to replace it."
            )

    state_dict_path = run_uce(
        emitter=args.emitter,
        checkpoint=args.checkpoint,
        upstream_script=args.upstream_script,
        output_folder=args.output_folder,
        python_executable=args.python_executable,
        working_directory=args.working_directory,
        dry_run=args.dry_run,
    )
    if not args.dry_run and args.expected_model_folder:
        state_dict_path = materialize_expected_model_path(
            str(state_dict_path), args.expected_model_folder
        )
    if args.upload_to_hf:
        token = args.hf_token or os.getenv("HF_TOKEN")
        if not token:
            parser.error("--upload-to-hf requires --hf-token or HF_TOKEN")
        upload_file_asset(
            state_dict_path,
            f"models/uce/{args.emitter}/unet_state_dict.pth",
            repo_id=args.hf_repo_id,
            token=token,
        )
    print(f"UCE output: {state_dict_path}")


if __name__ == "__main__":
    main()
