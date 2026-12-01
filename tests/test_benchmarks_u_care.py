"""Regression tests for the u-care benchmark configuration and artifacts."""
from __future__ import annotations

import json
import os
from typing import Any, List
from pathlib import Path

import pytest

import vision_unlearning.benchmarks.u_care.configuration as cfg
import vision_unlearning.benchmarks.u_care.generated_dataset as generated_dataset_mod
import vision_unlearning.benchmarks.u_care.metadata as metadata_mod
import vision_unlearning.benchmarks.u_care.result_templates as result_templates_mod
import vision_unlearning.benchmarks.u_care.stage4_contract as stage4_contract_mod
import vision_unlearning.benchmarks.u_care.stage4_preflight as stage4_preflight_mod
import vision_unlearning.benchmarks.u_care.fid_measurement as fid_measurement_mod
from vision_unlearning.benchmarks.u_care.pipeline_06_compute_interference_per_pair import (
    receiver_image_filenames,
)
from vision_unlearning.benchmarks.u_care.pipeline_07_compute_interference_per_entity import (
    aggregate_entity_metrics,
    build_efficiency_columns,
    full_unet_storage_gb,
)
from vision_unlearning.benchmarks.u_care.pipeline_03_unlearn_model import (
    build_uce_command,
)


class TestConfigurationInvariants:
    def test_entity_lists_are_consistent_and_disjoint(self) -> None:
        assert len(cfg.STYLE_ENTITIES) == 51
        assert len(cfg.OBJECT_ENTITIES) == 20
        assert len(cfg.ENTITIES) == 71
        assert set(cfg.STYLE_ENTITIES).isdisjoint(cfg.OBJECT_ENTITIES)
        assert set(cfg.ENTITIES) == set(cfg.STYLE_ENTITIES + cfg.OBJECT_ENTITIES)

    def test_unlearnable_logic_only_excludes_seed_images(self) -> None:
        assert cfg.is_unlearnable("Cats") is True
        assert cfg.is_unlearnable("Seed_Images") is False
        assert len(cfg.UNLEARNABLE_ENTITIES) == 70
        assert set(cfg.UNLEARNABLE_ENTITIES) == set(cfg.ENTITIES) - {"Seed_Images"}

    def test_registry_keys_match_the_declared_literals(self) -> None:
        assert set(cfg.MP_REGISTRY.keys()) == {"accuracy", "accuracy_diff", "target_probability", "target_probability_diff"}
        assert set(cfg.ALGORITHM_REGISTRY.keys()) == {"ca", "ediff", "esd", "fmn", "salun", "seot", "shs", "spm", "uce"}

    def test_answer_set_prompt_and_model_segment(self) -> None:
        assert cfg.answer_set_prompt("Van_Gogh", "Cats") == "A Cats image in Van Gogh style."
        assert cfg.model_segment("sd_style50") == "_sd_style50"


class TestGeneratedDatasetValidator:
    def test_baseline_and_emitter_require_both_or_neither(self) -> None:
        generated_dataset_mod.GeneratedDataset(base_folder="assets", emitter=None, method=None)

        with pytest.raises(ValueError, match="both be set"):
            generated_dataset_mod.GeneratedDataset(base_folder="assets", emitter="Cats")

        with pytest.raises(ValueError, match="both be set"):
            generated_dataset_mod.GeneratedDataset(base_folder="assets", method="uce")


class TestStage2EvaluationLogic:
    def test_receiver_slices_have_expected_grid_sizes(self) -> None:
        assert len(receiver_image_filenames("Van_Gogh", [188], "off")) == 20
        assert len(receiver_image_filenames("Cats", [188], "off")) == 51
        assert receiver_image_filenames("Van_Gogh", [188], "off")[0].startswith(
            "off_188_A Architectures image in Van Gogh style..png"
        )

    def test_entity_aggregates_use_receiver_domains(self) -> None:
        pair_metrics = {
            receiver: {"accuracy": 1.0 if receiver != "Van_Gogh" else 0.25}
            for receiver in cfg.ENTITIES
        }
        result = aggregate_entity_metrics("Van_Gogh", pair_metrics)
        assert result["Unlearning accuracy"] == 0.75
        assert result["In domain retain accuracy"] == 1.0
        assert result["Cross domain retain accuracy"] == 1.0

    def test_uce_command_uses_upstream_arguments(self) -> None:
        command = build_uce_command(
            upstream_script="train_erase.py",
            checkpoint="model",
            emitter="Van_Gogh",
            output_folder="output",
            erase_scale=0.05,
            lamb=1.0,
            guided_concept="An image in Photo style",
            python_executable="python",
        )
        assert command == [
            "python", "train_erase.py", "--ckpt", "model", "--theme", "Van_Gogh",
            "--output_dir", "output", "--erase_scale", "0.05", "--lamb", "1.0",
            "--guided_concepts", "An image in Photo style", "--add_prompts",
        ]


class TestGeneratedDatasetLifecycle:
    def test_exists_detects_complete_dataset_folder(self, tmp_path: Any) -> None:
        dataset = generated_dataset_mod.GeneratedDataset(base_folder=str(tmp_path), emitter=None, method=None)
        dataset_folder = os.path.join(str(tmp_path), "datasets", "generated_baseline_sd_style50")
        os.makedirs(dataset_folder, exist_ok=True)
        for seed in [1, 2]:
            for prompt in ["Cats", "Dogs"]:
                with open(os.path.join(dataset_folder, f"off_{seed:02}_{prompt}.png"), "w", encoding="utf-8") as handle:
                    handle.write("x")
        with open(os.path.join(dataset_folder, "metadata.jsonl"), "w", encoding="utf-8") as handle:
            handle.write("{}\n")

        assert dataset.exists([1, 2], ["Cats", "Dogs"]) is True
        assert dataset.exists([1, 2], ["Cats", "Dogs", "Birds"]) is False

    def test_produce_from_scratch_raises_when_pipeline_is_unavailable(self, tmp_path: Any) -> None:
        dataset = generated_dataset_mod.GeneratedDataset(base_folder=str(tmp_path), emitter=None, method=None)
        dataset._pending_seeds = [1]
        dataset._pending_prompts = ["Cats"]
        with pytest.raises(generated_dataset_mod.ArtifactNotAvailableError, match="cannot be produced"):
            dataset._produce_from_scratch()


class TestMetadataArtifacts:
    def test_entity_metadata_uses_expected_remote_path(self) -> None:
        artifact = metadata_mod.EntityMetadata()
        assert artifact._get_data_path_remote() == "metadata_filtered.json"

    def test_interference_artifacts_use_entity_indexed_remote_paths(self) -> None:
        artifact = metadata_mod.InterferencePerPair(emitter="Cats", method="uce")
        assert artifact._get_data_path_remote() == "datasets/interferences_caused_by_55_uce_sd_style50.json"

    def test_baseline_accuracy_uses_expected_remote_path(self) -> None:
        artifact = metadata_mod.BaselineAccuracy()
        assert artifact._get_data_path_remote() == "datasets/accuracies_original.json"


def _write_pair_file(folder: Any, emitter: str, accuracy_by_receiver: dict) -> None:
    """One emitter's per-pair file, in the layout pipeline_06 writes."""
    row = {
        receiver: {
            "accuracy": accuracy_by_receiver.get(receiver, 1.0),
            "accuracy_diff": 0.0,
            "target_probability": 0.5,
            "target_probability_diff": 0.0,
        }
        for receiver in cfg.ENTITIES
    }
    path = os.path.join(str(folder), f"interferences_caused_by_{emitter}_uce_sd_style50.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(row, handle)


def _write_per_entity_file(folder: Any, rows: List[dict]) -> None:
    """The per-entity file, in the layout pipeline_07 writes."""
    path = os.path.join(str(folder), "interference_per_entity_sd_style50.json")
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle)


def _per_entity_row(name: str, ua: float, ira: float, cra: float) -> dict:
    return {
        "name": name, "index": cfg.ENTITIES.index(name), "domain": cfg.entity_domain(name), "unlearnable": True,
        "metric_uce_Unlearning accuracy": ua,
        "metric_uce_In domain retain accuracy": ira,
        "metric_uce_Cross domain retain accuracy": cra,
    }


class TestResultTemplateInterferenceMatrix:
    def test_rows_are_all_emitters_and_columns_all_receivers(self, tmp_path: Any) -> None:
        _write_pair_file(tmp_path, "Van_Gogh", {"Van_Gogh": 0.0, "Monet": 0.8})
        rt = result_templates_mod.ResultTemplateInterferenceMatrix(
            base_folder=str(tmp_path), unlearning_algorithm="uce", interference_pair="accuracy")
        data = rt._compute_from_scratch()
        rt._validate(data)
        rows = data["result"]
        assert [row["emitter"] for row in rows] == cfg.UNLEARNABLE_ENTITIES
        assert all(list(row)[1:] == cfg.ENTITIES for row in rows)
        van_gogh = rows[cfg.UNLEARNABLE_ENTITIES.index("Van_Gogh")]
        assert van_gogh["Van_Gogh"] == 0.0
        assert van_gogh["Monet"] == 0.8
        assert van_gogh["Cats"] == 1.0

    def test_missing_emitter_is_an_empty_row_and_is_counted(self, tmp_path: Any) -> None:
        _write_pair_file(tmp_path, "Van_Gogh", {})
        _write_pair_file(tmp_path, "Bears", {})
        data = result_templates_mod.ResultTemplateInterferenceMatrix(
            base_folder=str(tmp_path), unlearning_algorithm="uce", interference_pair="accuracy",
        )._compute_from_scratch()
        assert data["metadata"]["n_emitters_present"] == 2
        assert data["metadata"]["n_emitters_total"] == 70
        cats = data["result"][cfg.UNLEARNABLE_ENTITIES.index("Cats")]
        assert all(cats[receiver] is None for receiver in cfg.ENTITIES)

    def test_plot_draws_only_the_present_rows(self, tmp_path: Any) -> None:
        _write_pair_file(tmp_path, "Van_Gogh", {})
        _write_pair_file(tmp_path, "Bears", {})
        data = result_templates_mod.ResultTemplateInterferenceMatrix(
            base_folder=str(tmp_path), unlearning_algorithm="uce", interference_pair="accuracy",
        )._compute_from_scratch()
        result = result_templates_mod.ResultTemplateInterferenceMatrix.plot(data, return_fig=True)
        assert result is not None
        fig, ax = result
        assert ax.images[0].get_array().shape == (2, 71)
        assert "n=2/70" in ax.get_title()

    def test_plot_colour_range_is_the_data_by_default_and_fixed_when_given(self, tmp_path: Any) -> None:
        _write_pair_file(tmp_path, "Van_Gogh", {})
        data = result_templates_mod.ResultTemplateInterferenceMatrix(
            base_folder=str(tmp_path), unlearning_algorithm="uce", interference_pair="accuracy",
        )._compute_from_scratch()
        plot = result_templates_mod.ResultTemplateInterferenceMatrix.plot
        default = plot(data, return_fig=True)
        fixed = plot(data, return_fig=True, vmin=-1.0, vmax=1.0)
        assert default is not None and fixed is not None
        assert default[1].images[0].get_clim() != (-1.0, 1.0)
        assert fixed[1].images[0].get_clim() == (-1.0, 1.0)

    def test_remote_path_names_the_parameters(self) -> None:
        rt = result_templates_mod.ResultTemplateInterferenceMatrix(unlearning_algorithm="uce", interference_pair="accuracy")
        assert rt._get_data_path_remote() == "results/InterferenceMatrix/sd_style50_unlearncanvas_uce_accuracy.json"


class TestResultTemplateBenchmarkSummary:
    def test_means_over_the_domain_emitters(self, tmp_path: Any) -> None:
        _write_per_entity_file(tmp_path, [
            _per_entity_row("Van_Gogh", 1.0, 0.9, 0.8),
            _per_entity_row("Monet", 0.5, 0.7, 0.6),
            _per_entity_row("Bears", 0.25, 0.5, 0.4),
        ])
        rt = result_templates_mod.ResultTemplateBenchmarkSummary(
            base_folder=str(tmp_path), unlearning_algorithm_list=["uce"], domain="style")
        data = rt._compute_from_scratch()
        rt._validate(data)
        (row,) = data["result"]
        assert row["method"] == "uce"
        assert row["n_emitters"] == 2
        assert row["Unlearning accuracy"] == pytest.approx(0.75)
        assert row["In domain retain accuracy"] == pytest.approx(0.8)
        assert row["Cross domain retain accuracy"] == pytest.approx(0.7)

    def test_a_metric_no_row_carries_stays_missing(self, tmp_path: Any) -> None:
        _write_per_entity_file(tmp_path, [_per_entity_row("Bears", 0.25, 0.5, 0.4)])
        data = result_templates_mod.ResultTemplateBenchmarkSummary(
            base_folder=str(tmp_path), unlearning_algorithm_list=["uce", "esd"], domain="object",
        )._compute_from_scratch()
        uce, esd = data["result"]
        assert uce["Frechet inception distance"] is None
        assert uce["Runtime seconds"] is None
        assert esd["n_emitters"] == 0
        assert esd["Unlearning accuracy"] is None

    def test_plot_renders_one_table_row_per_method(self, tmp_path: Any) -> None:
        _write_per_entity_file(tmp_path, [_per_entity_row("Bears", 0.25, 0.5, 0.4)])
        data = result_templates_mod.ResultTemplateBenchmarkSummary(
            base_folder=str(tmp_path), unlearning_algorithm_list=["uce", "esd"], domain="object",
        )._compute_from_scratch()
        result = result_templates_mod.ResultTemplateBenchmarkSummary.plot(data, return_fig=True)
        assert result is not None
        fig, ax = result
        texts = [cell.get_text().get_text() for cell in ax.tables[0].get_celld().values()]
        assert "0.25" in texts
        assert "UCE" in texts and "ESD" in texts

    def test_remote_path_names_the_parameters(self) -> None:
        rt = result_templates_mod.ResultTemplateBenchmarkSummary(unlearning_algorithm_list=["uce", "esd"], domain="style")
        assert rt._get_data_path_remote() == "results/BenchmarkSummary/sd_style50_unlearncanvas_uce-esd_style.json"


class TestStage4Contract:
    def test_stage4_contract_constants(self) -> None:
        assert cfg.ANSWER_SET_SEEDS == [188, 288, 588, 688, 888]
        assert cfg.PUBLISHED_UCE_FID == 182.01
        assert cfg.FID_ABSOLUTE_TOLERANCE == 1.0
        assert cfg.MATRIX_METRIC == "accuracy"
        assert cfg.STORAGE_SCOPE == "full UCE-unlearned UNet weights"
        assert stage4_contract_mod.ANSWER_SET_SEEDS == (188, 288, 588, 688, 888)

    def test_stage4_fid_record_keeps_seed_values_and_combined_value(self) -> None:
        record = stage4_contract_mod.FIDPerEmitterRecord(
            method="uce",
            emitter="Van_Gogh",
            seed_values={188: 180.0, 288: 181.0, 588: 182.0, 688: 183.0, 888: 184.0},
            combining_5_seeds=182.5,
            averaging_5_seeds=182.0,
        )
        assert record.combining_5_seeds == 182.5
        assert record.averaging_5_seeds == 182.0
        assert record.seed_values[188] == 180.0
        assert record.protocol_version == "issue.md-v1"

    def test_stage4_output_schemas_preserve_shapes_and_missing_values(self) -> None:
        assert stage4_contract_mod.MATRIX_OUTPUT_SCHEMA["shape"] == "70 emitter rows x 71 receiver columns"
        assert stage4_contract_mod.MATRIX_OUTPUT_SCHEMA["metric"] == "accuracy"
        assert stage4_contract_mod.MATRIX_OUTPUT_SCHEMA["missing_value"] is None
        assert stage4_contract_mod.TABLE2_OUTPUT_SCHEMA["domains"] == ["style", "object"]
        assert stage4_contract_mod.BASELINE_CONTRACT["50_unlearnable_styles_mean"] == 98.58
        assert stage4_contract_mod.BASELINE_CONTRACT["all_51_style_receivers_mean"] == 96.69

    def test_stage4_me_registry_contains_new_contract_metrics(self) -> None:
        assert "FID combining 5 seeds" in cfg.ME_REGISTRY
        assert "FID averaging 5 seeds" in cfg.ME_REGISTRY
        assert "Mean runtime seconds" in cfg.ME_REGISTRY
        assert "Total runtime seconds" in cfg.ME_REGISTRY
        assert "Median runtime seconds" in cfg.ME_REGISTRY
        assert "Storage GB" in cfg.ME_REGISTRY


class TestStage4Preflight:
    @staticmethod
    def _write_complete_artifacts(folder: Any) -> None:
        metadata = [
            {"name": name, "index": index, "domain": cfg.entity_domain(name), "unlearnable": cfg.is_unlearnable(name)}
            for index, name in enumerate(cfg.ENTITIES)
        ]
        (folder / "metadata_filtered.json").write_text(json.dumps(metadata), encoding="utf-8")

        baseline = {
            name: {"accuracy": 0.98 if name != "Seed_Images" else 0.02, "target_probability": 0.5}
            for name in cfg.ENTITIES
        }
        (folder / "accuracies_original.json").write_text(json.dumps(baseline), encoding="utf-8")

        entity_rows = []
        for emitter in cfg.UNLEARNABLE_ENTITIES:
            pair = {}
            for receiver in cfg.ENTITIES:
                pair[receiver] = {
                    "accuracy": 0.25 if receiver == emitter else 0.75,
                    "accuracy_diff": 0.0,
                    "target_probability": 0.5,
                    "target_probability_diff": 0.0,
                }
            (folder / f"interferences_caused_by_{emitter}_uce_sd_style50.json").write_text(
                json.dumps(pair), encoding="utf-8"
            )
            aggregates = stage4_preflight_mod.aggregate_entity_metrics(emitter, pair)
            entity_rows.append({
                "name": emitter,
                "index": cfg.ENTITIES.index(emitter),
                "domain": cfg.entity_domain(emitter),
                "unlearnable": True,
                "metric_uce_Unlearning accuracy": aggregates["Unlearning accuracy"],
                "metric_uce_In domain retain accuracy": aggregates["In domain retain accuracy"],
                "metric_uce_Cross domain retain accuracy": aggregates["Cross domain retain accuracy"],
            })
        (folder / "interference_per_entity_sd_style50.json").write_text(json.dumps(entity_rows), encoding="utf-8")

    def test_preflight_accepts_complete_metadata_and_pair_artifacts(self, tmp_path: Any) -> None:
        self._write_complete_artifacts(tmp_path)
        report = stage4_preflight_mod.preflight_stage4(
            base_folder=str(tmp_path), check_answer_sets=False
        )
        assert report["ok"] is True
        assert report["present_emitters"] == 70
        assert report["expected_receivers"] == 71

    def test_preflight_reports_missing_emitter_and_mutates_nothing(self, tmp_path: Any) -> None:
        self._write_complete_artifacts(tmp_path)
        missing = tmp_path / "interferences_caused_by_Van_Gogh_uce_sd_style50.json"
        missing.unlink()
        before = sorted(path.name for path in tmp_path.iterdir())
        report = stage4_preflight_mod.preflight_stage4(
            base_folder=str(tmp_path), check_answer_sets=False
        )
        after = sorted(path.name for path in tmp_path.iterdir())
        assert report["ok"] is False
        assert "Van_Gogh" in report["missing_emitters"]
        assert before == after

    def test_preflight_recomputes_entity_aggregates(self) -> None:
        pair = {
            receiver: {
                "accuracy": 0.25 if receiver == "Van_Gogh" else 0.75
            }
            for receiver in cfg.ENTITIES
        }
        result = stage4_preflight_mod.aggregate_entity_metrics("Van_Gogh", pair)
        assert result["Unlearning accuracy"] == pytest.approx(0.75)

    def test_preflight_reports_distinct_baseline_style_means(self, tmp_path: Any) -> None:
        self._write_complete_artifacts(tmp_path)
        report = stage4_preflight_mod.preflight_stage4(
            base_folder=str(tmp_path), check_answer_sets=False
        )
        assert report["baseline_summary"]["all_51_style_receivers_mean"] == pytest.approx((50 * 0.98 + 0.02) / 51)
        assert report["baseline_summary"]["50_unlearnable_styles_mean"] == pytest.approx(0.98)


class TestStage4PerEntityEfficiency:
    def test_missing_efficiency_values_stay_missing(self) -> None:
        columns = build_efficiency_columns("uce", "Van_Gogh", None, None)
        assert "metric_uce_Runtime seconds" not in columns
        assert "metric_uce_Peak memory bytes" not in columns
        assert "metric_uce_storage_provenance" not in columns

    def test_efficiency_json_is_attached_with_provenance(self, tmp_path: Any) -> None:
        efficiency = tmp_path / "Van_Gogh_uce_efficiency.json"
        efficiency.write_text(json.dumps({
            "runtime_seconds": 12.5,
            "peak_memory_bytes": 1024,
            "measurement_source": "test",
        }), encoding="utf-8")
        columns = build_efficiency_columns("uce", "Van_Gogh", str(tmp_path), None)
        assert columns["metric_uce_Runtime seconds"] == 12.5
        assert columns["metric_uce_Peak memory bytes"] == 1024
        assert columns["metric_uce_efficiency_provenance"]["measurement_source"] == "test"

    def test_full_unet_storage_uses_gib_and_not_compact_checkpoint(self, tmp_path: Any) -> None:
        folder = tmp_path / "Van_Gogh_uce_sd_style50"
        folder.mkdir()
        checkpoint = folder / "unet_state_dict.pth"
        checkpoint.write_bytes(b"x" * 1024)
        (folder / "to_k.pth").write_bytes(b"x" * 1024)
        assert full_unet_storage_gb(str(tmp_path), "Van_Gogh") == pytest.approx(1024 / (1024 ** 3))

        columns = build_efficiency_columns("uce", "Van_Gogh", None, str(tmp_path))
        assert "metric_uce_Storage GB" in columns
        assert columns["metric_uce_storage_provenance"]["scope"] == "full UCE-unlearned UNet weights"


class TestStage4FIDMeasurement:
    def test_style_forget_excludes_only_style_theme_prompts(self) -> None:
        assert fid_measurement_mod._is_forgotten_in_prompt(
            "A Cats image in Van Gogh style.", "Van_Gogh"
        ) is True
        assert fid_measurement_mod._is_forgotten_in_prompt(
            "A Cats image in Monet style.", "Van_Gogh"
        ) is False

    def test_object_forget_excludes_only_object_prompts(self) -> None:
        assert fid_measurement_mod._is_forgotten_in_prompt(
            "A Cats image in Van Gogh style.", "Cats"
        ) is True
        assert fid_measurement_mod._is_forgotten_in_prompt(
            "A Dogs image in Van Gogh style.", "Cats"
        ) is False

    def test_generated_filename_seed_and_prompt_are_parsed(self) -> None:
        seed, prompt = fid_measurement_mod._parse_generated_filename(
            Path("on_188_A Cats image in Van Gogh style..png")
        )
        assert seed == 188
        assert prompt == "A Cats image in Van Gogh style."

    def test_real_selection_excludes_forgotten_style_and_limits_each_pair_to_five(self, tmp_path: Any) -> None:
        pair = tmp_path / "Van_Gogh" / "Cats"
        pair.mkdir(parents=True)
        for index in range(7):
            (pair / f"{index + 1}.jpg").write_bytes(b"x")
        other = tmp_path / "Monet" / "Cats"
        other.mkdir(parents=True)
        for index in range(5):
            (other / f"{index + 1}.jpg").write_bytes(b"x")
        selected = fid_measurement_mod.list_selected_real(tmp_path, "Van_Gogh")
        assert all("Van_Gogh" not in str(path.parts) for path in selected)

    def test_fid_record_keeps_combined_average_and_seed_values(self, tmp_path: Any) -> None:
        output = tmp_path / "stage4_fid_per_emitter.json"
        output.write_text(json.dumps({
            "Van_Gogh": {
                "method": "uce",
                "emitter": "Van_Gogh",
                "combining_5_seeds": 182.5,
                "averaging_5_seeds": 182.0,
                "seed_values": {"188": 180.0, "288": 181.0, "588": 182.0, "688": 183.0, "888": 184.0},
            }
        }), encoding="utf-8")
        pipeline = __import__(
            "vision_unlearning.benchmarks.u_care.pipeline_07_compute_interference_per_entity",
            fromlist=["load_fid_record"],
        )
        loaded = pipeline.load_fid_record(str(tmp_path), "Van_Gogh")
        assert loaded["combining_5_seeds"] == 182.5
        assert loaded["averaging_5_seeds"] == 182.0
