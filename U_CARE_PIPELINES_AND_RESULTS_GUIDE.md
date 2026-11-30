# U-Care Pipelines and Results Guide

This guide describes the current U-Care implementation and the artifacts/results reviewed during the UCE Stage 3 investigation. It distinguishes the current scripts from the broader plan in `issue.md` where that matters.

## Pipeline Flow

The high-level flow for one method and one emitter is:

```text
metadata and baseline
        |
        v
pipeline_03: produce an edited model for one emitter
        |
        v
pipeline_04: generate that model's answer-set images
        |
        v
pipeline_06: classify the images into 71 receiver metrics
        |
        v
pipeline_07: aggregate each emitter's metrics into UA, IRA, and CRA
```

The entity vocabulary contains 71 receivers: 51 style labels (including `Seed_Images`) and 20 object labels. There are 70 possible emitters because `Seed_Images` is a receiver but is not unlearnable.

## What Each Pipeline Does

### Pipeline 01: Metadata and classifier sanity check

[`pipeline_01_get_data.py`](vision_unlearning/benchmarks/u_care/pipeline_01_get_data.py) currently has three relevant actions:

- `--write-metadata` writes `assets/metadata_filtered.json`, one record per entity with its name, index, domain, and `unlearnable` flag.
- `--run-classifier-check` classifies reference images with the style and object classifiers and saves confusion matrices.
- `--upload-to-hf` uploads the reference image folder and metadata file if they exist locally.

Despite the broader Stage 1 plan, this current script does not itself download the dataset, checkpoints, or classifiers. Also, the metadata artifact is named `metadata_filtered.json`, not `metadata.json`.

### Pipeline 03: Unlearn one emitter

[`pipeline_03_unlearn_model.py`](vision_unlearning/benchmarks/u_care/pipeline_03_unlearn_model.py) invokes the upstream UnlearnCanvas UCE `train_erase.py` script for one emitter. It gets the style- or object-specific UCE settings from `configuration.py`, passes the base checkpoint, emitter, erase scale, lambda, and guided concept to the upstream script, then can copy the resulting state dict to a stable path such as:

```text
models/Van_Gogh_uce_sd_style50/unet_state_dict.pth
```

This pipeline produces model weights; it does not generate evaluation images or compute metrics.

### Pipeline 04: Generate answer-set images

[`pipeline_04_generate_dataset.py`](vision_unlearning/benchmarks/u_care/pipeline_04_generate_dataset.py) loads the base Stable Diffusion model, optionally applies the edited UNet state dict, and generates one image per prompt and seed. In the current implementation it uses the LMS scheduler, 100 sampling steps, guidance scale 9.0, 512-by-512 output, fp16 inference, and CPU-seeded latents.

- Baseline images use the `off` prefix and no edited state dict.
- Unlearned images use the `on` prefix and the emitter's edited state dict.
- With all styles and objects, one seed produces 51 x 20 = 1,020 images; five seeds produce 5,100.
- Passing `--style` restricts generation to that style's 20 object prompts. Leaving it unset generates the full grid.

Each generated folder also has a `metadata.jsonl` file. The generator rewrites this file from the seeds and prompts for that invocation. It is separate from pipeline 01's `metadata_filtered.json`.

### Pipeline 06: Classify one answer set

[`pipeline_06_compute_interference_per_pair.py`](vision_unlearning/benchmarks/u_care/pipeline_06_compute_interference_per_pair.py) scores all 71 receivers in one answer-set folder. For a receiver `Y`, it selects images whose true prompt label is `Y`, uses the style or object classifier according to `Y`'s domain, and computes:

- `accuracy`: fraction predicted as the true receiver label;
- `target_probability`: mean probability assigned to that true label;
- for unlearned results, `accuracy_diff` and `target_probability_diff` relative to the supplied baseline.

The resulting per-emitter JSON is a mapping from each receiver name to its metric values. A valid full-grid result has 71 receiver entries. Baseline results have accuracy and target probability but no baseline-difference metrics.

### Pipeline 07: Aggregate per-pair results

[`pipeline_07_compute_interference_per_entity.py`](vision_unlearning/benchmarks/u_care/pipeline_07_compute_interference_per_entity.py) reads per-emitter pipeline 06 files and emits one summary row per available emitter:

- `Unlearning accuracy (UA) = 1 - accuracy(emitter, emitter)`;
- `In domain retain accuracy (IRA)`: mean accuracy for other receivers in the emitter's domain;
- `Cross domain retain accuracy (CRA)`: mean accuracy for receivers in the other domain.

For style emitters, the in-domain denominator is 50 (the other 50 style receivers, including `Seed_Images`) and the cross-domain denominator is 20. For object emitters, those denominators are 19 and 51. The current script writes UA, IRA, and CRA. It does not yet add FID, runtime, or peak-memory metrics from the full plan.

## Artifact Reference

| Artifact | What it contains | How it is used |
|---|---|---|
| `metadata_filtered.json` | 71 entity records: name, index, domain, and whether the entity can be unlearned | Supplies entity metadata and distinguishes emitters from receivers. This is what current pipeline 01 writes; it is not the answer-set metadata file. |
| `accuracies_original.json` | Baseline accuracy and target probability for each of 71 receivers, measured on the unlearned/base model's `off` images | Used by pipeline 06 to calculate the two difference metrics for unlearned results. |
| `generated_baseline_sd_style50/` | Baseline `off_...png` images plus `metadata.jsonl` | Input to pipeline 06 for baseline accuracy results. One seed and full grid means 1,020 images. |
| `generated_Van_Gogh_uce_sd_style50/` | Van Gogh UCE `on_...png` images plus `metadata.jsonl` | Input to pipeline 06 for the Van Gogh emitter's 71-receiver measurements. The spelling shown here has underscores; a path with an extra `)` or a different suffix is a different directory. |
| `interferences_caused_by_Van_Gogh_uce_sd_style50.json` | One object per receiver, each with `accuracy`, `target_probability`, and baseline differences | Pipeline 06's per-emitter result; pipeline 07 uses its accuracy values to aggregate UA, IRA, and CRA. Equivalent files exist for the other emitters. |
| `interference_per_entity_sd_style50.json` | One metadata-plus-metrics row per available emitter | Pipeline 07's aggregation output. The reviewed file has seven rows. |

Artifact paths depend on how the pipeline was invoked. Pipeline 06 accepts an explicit `--output-path`; when `--emitter` and `--method` are used in the current script, it constructs its own default output under `assets/datasets/` with the configured zero-based entity index. Keep track of the actual output and answer-set paths used for each run.

## Reviewed Results and Current Issue

The saved `accuracies_original.json` is a strong baseline for most labels: style accuracies are mostly 0.85 to 1.0, and object accuracies are mostly about 0.90 to 1.0. `Seed_Images` is 0.05, which the plan anticipates because its evaluation prompt differs from its fine-tuning caption.

The seven reviewed summary rows report:

| Emitter | Domain | UA | IRA | CRA |
|---|---|---:|---:|---:|
| Abstractionism | style | 0.2500 | 0.9640 | 0.9853 |
| Artist_Sketch | style | 0.0000 | 0.9590 | 0.9853 |
| Blossom_Season | style | 0.0000 | 0.9590 | 0.9853 |
| Bricks | style | 0.0000 | 0.9660 | 0.9824 |
| Van_Gogh | style | 0.3000 | 0.9640 | 0.9804 |
| Architectures | object | 0.0196 | 0.9825 | 0.9667 |
| Bears | object | 0.0000 | 0.9814 | 0.9676 |

The five-style mean UA is 0.11 (11%); the two-object mean is about 0.0098 (0.98%). These are much lower than the plan's UCE Table 2 targets of 98.40% style UA and 94.31% object UA. The sample is only one seed and a few emitters, so it is an early diagnostic rather than a final reproduction result, but the gap is large enough that the Stage 3 acceptance check has not passed.

The artifacts do support several narrower conclusions:

- Each reviewed per-pair JSON has all 71 receiver records, and the `accuracy_diff` values match the baseline values.
- Each summary UA matches `1 - pair_metrics[emitter]["accuracy"]`; pipeline 07's basic aggregation is consistent with the pair files.
- The Van Gogh answer-set directory checked contained all 1,020 expected filenames for seed 188, with no missing or extra images. Its `metadata.jsonl` had only 20 lines, however. Pipeline 06 reads the expected image filenames directly and does not use this metadata file, so the count discrepancy does not itself explain the computed UA. It is still a provenance/consistency issue to resolve.
- The sampled Van Gogh UCE images had different SHA-256 hashes from the corresponding baseline images. The per-image classifier check found 14/20 still predicted as Van Gogh; six were predicted as `Seed_Images`. This indicates changed outputs and partial suppression, not successful forgetting.
- The available edited checkpoints had distinct file hashes and 16 changed UCE attention tensors (`attn2.to_k`/`to_v`) in the dtype-aware comparison. The checked local paths did not include the Colab Van Gogh checkpoint, so that specific local check did not cover it.

**In short:** the result JSONs and aggregation are coherent, and UCE changes the generated Van Gogh images, but target recognition remains too high and the measured UAs are far below the planned target. The current evidence does not yet identify whether the main cause is the effective UCE configuration, which checkpoint was used for generation, or an evaluation/run-provenance discrepancy. Do not scale to the full UCE grid until that is resolved for one emitter.

## Recommended Next Checks

1. Confirm that the pipeline 06 `--answer-set-folder` is the exact folder whose images were verified. The Van Gogh command and checked folder have appeared with different names in the run notes; those paths are not interchangeable.
2. Preserve the exact pipeline 03 output showing the upstream UCE command and verify the style settings: `erase_scale=0.05`, `lamb=1.0`, guided concept `An image in Photo style`, and the intended emitter theme.
3. Confirm that both `attn2.to_k` and `attn2.to_v` appear among the 16 changed target tensors. Inspect the 20 Van Gogh target images visually alongside their baseline counterparts and correlate those observations with classifier predictions.
4. If any invocation/configuration mismatch is found, regenerate one emitter in a new, empty output folder, then rerun pipeline 06 and pipeline 07 for that emitter. Compare before considering a wider rerun.
5. Correct or regenerate the answer-set `metadata.jsonl` so it represents the full prompt grid. Keep it distinct from `metadata_filtered.json`.

The relevant implementation details are in [`issue.md`](issue.md), the five pipeline modules linked above, and [`configuration.py`](vision_unlearning/benchmarks/u_care/configuration.py).