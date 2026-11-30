"""Resolved Stage 4 UCE metric and artifact contract.

This module is intentionally declarative.  It does not recompute metrics or read
image artifacts.  Pipelines should import these constants and schemas to keep
phase 2 onward consistent with the implementation plan.
"""
from __future__ import annotations

from typing import Dict, Literal, Optional

from pydantic import BaseModel, Field

from vision_unlearning.benchmarks.u_care import configuration as cfg


PUBLISHED_UCE_FID = cfg.PUBLISHED_UCE_FID
FID_ABSOLUTE_TOLERANCE = cfg.FID_ABSOLUTE_TOLERANCE
FID_PROTOCOL_VERSION = cfg.FID_PROTOCOL_VERSION
ANSWER_SET_SEEDS = tuple(cfg.ANSWER_SET_SEEDS)
IMAGES_PER_EMITTER_SEED = 1020
IMAGES_PER_EMITTER_FULL_PROTOCOL = 5100
MATRIX_SHAPE = (70, 71)
MATRIX_METRIC = cfg.MATRIX_METRIC
STORAGE_SCOPE = cfg.STORAGE_SCOPE
STORAGE_UNIT = cfg.STORAGE_UNIT
RUNTIME_UNIT = "seconds"
PEAK_MEMORY_UNIT = "bytes"


class FIDPerEmitterRecord(BaseModel):
    """Per-emitter FID contract.

    ``seed_values`` contains the five individual seed FIDs.  ``combining_5_seeds``
    pools all 5,100 generated images with the corresponding real images and
    computes one FID.  ``averaging_5_seeds`` is the arithmetic mean of the five
    entries in ``seed_values``.
    """

    method: Literal["uce"]
    emitter: str
    combining_5_seeds: Optional[float] = None
    averaging_5_seeds: Optional[float] = None
    seed_values: Dict[int, float] = Field(default_factory=dict)
    protocol_version: str = FID_PROTOCOL_VERSION
    published_comparison_value: float = PUBLISHED_UCE_FID
    absolute_tolerance: float = FID_ABSOLUTE_TOLERANCE


class EfficiencyPerEmitterRecord(BaseModel):
    """Per-emitter wall-clock, GPU-memory, and storage provenance contract."""

    method: Literal["uce"]
    emitter: str
    runtime_seconds: Optional[float] = None
    peak_memory_bytes: Optional[int] = None
    storage_bytes: Optional[int] = None
    storage_scope: str = STORAGE_SCOPE
    measurement_source: Optional[str] = None


class Stage4MethodSummaryRecord(BaseModel):
    """One Table 2-style record for a method/domain pair.

    UA/IRA/CRA are fractions in [0, 1] even though presentation may render
    percentages.  FID and efficiency values use their documented units.  Missing
    measurements remain ``None``; they are never replaced by zero.
    """

    method: Literal["uce"]
    domain: Literal["style", "object"]
    n_emitters: int
    unlearning_accuracy: Optional[float] = None
    in_domain_retain_accuracy: Optional[float] = None
    cross_domain_retain_accuracy: Optional[float] = None
    fid_combining_5_seeds: Optional[float] = None
    fid_averaging_5_seeds: Optional[float] = None
    mean_runtime_seconds: Optional[float] = None
    total_runtime_seconds: Optional[float] = None
    median_runtime_seconds: Optional[float] = None
    peak_memory_bytes: Optional[float] = None
    storage_gb: Optional[float] = None


TABLE2_OUTPUT_SCHEMA = {
    "record_shape": "one row per method/domain",
    "domains": ["style", "object"],
    "columns": [
        "method", "domain", "n_emitters", "unlearning_accuracy",
        "in_domain_retain_accuracy", "cross_domain_retain_accuracy",
        "fid_combining_5_seeds", "fid_averaging_5_seeds",
        "mean_runtime_seconds", "total_runtime_seconds",
        "median_runtime_seconds", "peak_memory_bytes", "storage_gb",
    ],
    "aggregation": "simple arithmetic mean over emitters in the domain; overall publishable values use all 70 emitters",
    "missing_value": None,
}

MATRIX_OUTPUT_SCHEMA = {
    "shape": "70 emitter rows x 71 receiver columns",
    "emitter_axis": "UNLEARNABLE_ENTITIES in configured order",
    "receiver_axis": "ENTITIES in configured order",
    "metric": MATRIX_METRIC,
    "value_semantics": "recognition accuracy fraction [0, 1]",
    "missing_value": None,
}

BASELINE_CONTRACT = {
    "50_unlearnable_styles_mean": 98.58,
    "all_51_style_receivers_mean": 96.69,
    "seed_images_receiver_included_in_ira": True,
    "baseline_percentage_fields": [
        "50_unlearnable_styles_mean",
        "all_51_style_receivers_mean",
    ],
}
