#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$SCRIPT_DIR/vision-unlearning/vision_unlearning/benchmarks/u_care" ]]; then
  WORKSPACE_DIR="$SCRIPT_DIR"
  PYTHON_PACKAGE_ROOT="$WORKSPACE_DIR/vision-unlearning"
elif [[ -d "$SCRIPT_DIR/vision_unlearning/benchmarks/u_care" ]]; then
  WORKSPACE_DIR="$SCRIPT_DIR"
  PYTHON_PACKAGE_ROOT="$WORKSPACE_DIR"
elif [[ -d "$SCRIPT_DIR/vision-unlearning/vision_unlearning" ]]; then
  WORKSPACE_DIR="$SCRIPT_DIR/vision-unlearning"
  PYTHON_PACKAGE_ROOT="$WORKSPACE_DIR"
else
  echo "Could not locate vision_unlearning/benchmarks/u_care relative to $SCRIPT_DIR" >&2
  exit 1
fi

PIPELINE_DIR="$PYTHON_PACKAGE_ROOT/vision_unlearning/benchmarks/u_care"
cd "$WORKSPACE_DIR"

CONDA_ENV="${CONDA_ENV:-vision_unlearn_stable}"
if [[ -n "${CONDA_EXE:-}" ]]; then
  source "$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  echo "conda is unavailable; activate the '$CONDA_ENV' environment before running this script." >&2
  exit 1
fi
conda activate "$CONDA_ENV"

PYTHON="${PYTHON:-python3}"
UPSTREAM_PYTHON="${UPSTREAM_PYTHON:-python}"
MODEL_PATH="${MODEL_PATH:-/home/leonardo/soham/huggingface_assets/style50_checkpoints/style50_checkpoints}"
UPSTREAM_SCRIPT="${UPSTREAM_SCRIPT:-$PIPELINE_DIR/uce_train_erase.py}"
UPSTREAM_WORKDIR="${UPSTREAM_WORKDIR:-/home/leonardo/soham/UnlearnCanvas/machine_unlearning/mu_unified_concept_editing_uce}"
MODEL_OUTPUT="${MODEL_OUTPUT:-/home/leonardo/soham/models}"
EFFICIENCY_OUTPUT="${EFFICIENCY_OUTPUT:-$MODEL_OUTPUT/uce_efficiency_runs}"
DATASET_ROOT="${DATASET_ROOT:-/home/leonardo/soham/huggingface_assets/datasets}"
REFERENCE_ROOT="${REFERENCE_ROOT:-$DATASET_ROOT/reference}"
RESULTS_DIR="${RESULTS_DIR:-/home/leonardo/soham/huggingface_assets/results/all_seeds/results}"
REPRESENTATIVE_EMITTERS=(Van_Gogh Bears)
FID_TOLERANCE="${FID_TOLERANCE:-1.0}"
RUN_UCE_MEASUREMENTS="${RUN_UCE_MEASUREMENTS:-1}"
RUN_REPRESENTATIVE_FID="${RUN_REPRESENTATIVE_FID:-1}"
RUN_FULL_FID="${RUN_FULL_FID:-1}"
ATTACH_RESULTS="${ATTACH_RESULTS:-1}"

mkdir -p "$EFFICIENCY_OUTPUT" "$RESULTS_DIR"
RUN_LOG="${RUN_LOG:-$RESULTS_DIR/stage4_measurements_$(date +%Y%m%d_%H%M%S).log}"
exec > >(tee -a "$RUN_LOG") 2>&1

export PYTHONPATH="$PYTHON_PACKAGE_ROOT${PYTHONPATH:+:$PYTHONPATH}"

require_path() {
  if [[ ! -e "$1" ]]; then
    echo "Required path does not exist: $1" >&2
    exit 1
  fi
}

require_path "$MODEL_PATH"
require_path "$UPSTREAM_SCRIPT"
require_path "$UPSTREAM_WORKDIR"
require_path "$DATASET_ROOT/generated_Van_Gogh_uce_sd_style50"
require_path "$DATASET_ROOT/generated_Bears_uce_sd_style50"

echo "Run log: $RUN_LOG"
echo "Python package root: $PYTHON_PACKAGE_ROOT"
echo "Results root: $RESULTS_DIR"

if [[ "$RUN_UCE_MEASUREMENTS" == "1" ]]; then
  for emitter in "${REPRESENTATIVE_EMITTERS[@]}"; do
    model_folder="$MODEL_OUTPUT/${emitter}_uce_sd_style50"
    echo "Measuring UCE runtime and GPU memory for $emitter"
    "$PYTHON" "$PIPELINE_DIR/pipeline_03_unlearn_model.py" \
      --emitter "$emitter" \
      --checkpoint "$MODEL_PATH" \
      --upstream-script "$UPSTREAM_SCRIPT" \
      --output-folder "$EFFICIENCY_OUTPUT" \
      --expected-model-folder "$model_folder" \
      --python-executable "$UPSTREAM_PYTHON" \
      --working-directory "$UPSTREAM_WORKDIR" \
      --overwrite
  done
fi

if [[ "$RUN_REPRESENTATIVE_FID" == "1" ]]; then
  require_path "$REFERENCE_ROOT"
  echo "Measuring representative FID for Van_Gogh"
  "$PYTHON" -m vision_unlearning.benchmarks.u_care.fid_measurement \
    --answer-set-root "$DATASET_ROOT" \
    --reference-root "$REFERENCE_ROOT" \
    --output "$RESULTS_DIR/stage4_fid_representative.json" \
    --emitter Van_Gogh \
    --fid-tolerance "$FID_TOLERANCE"
fi

if [[ "$RUN_FULL_FID" == "1" ]]; then
  require_path "$REFERENCE_ROOT"
  echo "Measuring FID for all 70 UCE emitters"
  "$PYTHON" -m vision_unlearning.benchmarks.u_care.fid_measurement \
    --answer-set-root "$DATASET_ROOT" \
    --reference-root "$REFERENCE_ROOT" \
    --output "$RESULTS_DIR/stage4_fid_per_emitter.json" \
    --fid-tolerance "$FID_TOLERANCE"
fi

if [[ "$ATTACH_RESULTS" == "1" ]]; then
  echo "Attaching FID, efficiency, and full-UNet storage values to per-entity results"
  "$PYTHON" "$PIPELINE_DIR/pipeline_07_compute_interference_per_entity.py" \
    --method uce \
    --base-folder "$RESULTS_DIR" \
    --efficiency-root "$EFFICIENCY_OUTPUT" \
    --model-output-root "$MODEL_OUTPUT" \
    --fid-output-root "$RESULTS_DIR"
fi

echo "Stage 4 measurements finished. Report: $RUN_LOG"