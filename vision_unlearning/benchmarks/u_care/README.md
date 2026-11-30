# u-care: UnlearnCanvas in the shared CARE formalism

This package re-expresses the UnlearnCanvas benchmark as a sibling benchmark to I-CARE within the shared artifact, registry, and result-template framework used by vision-unlearning.

The implementation follows the same formal structure as I-CARE, but the evaluation semantics differ: UnlearnCanvas measures forgetting and retainability with a trained image classifier rather than with embedding-style interference scores. The vocabulary below is therefore the formal contract of the u-care benchmark package, not a copy of the earlier I-CARE definitions.

## Scope and relation to the original benchmark

- Benchmark source: UnlearnCanvas (OPTML-Group/UnlearnCanvas).
- Goal: reproduce the benchmark as a typed, artifact-backed package that can be consumed by the same shared tooling as I-CARE.
- Single benchmark task: `unlearncanvas`.
- Base model: `sd_style50`.
- Evaluation protocol: one answer set per emitter and method, generated over the fixed prompt grid and default seeds `[188, 288, 588, 688, 888]`.

## Formal concepts

### Task

A task is the benchmark itself: `unlearncanvas`.
There is only one task in this package, so task identity is not repeated in artifact names.

### Entity

An entity is one of the benchmark concepts that can be unlearned or evaluated as a receiver.
The package uses a flat namespace with two disjoint entity families:

- `STYLE_ENTITIES`: 50 painting styles plus the special `Seed_Images` concept.
- `OBJECT_ENTITIES`: 20 object classes.

The combined entity set contains 71 names in total. Of these, 70 are unlearnable emitters; `Seed_Images` is the only non-unlearnable entity.

### Attribute

Each entity has the following attributes:

- `domain`: either `style` or `object`.
- `unlearnable`: `True` for all entities except `Seed_Images`, which is `False`.

The domain of an entity is determined by membership in the style or object list; the entity namespace is therefore safe to use as a single flat list for indexing and evaluation.

### Model

The benchmark uses a single base generation model family:

- `sd_style50`

This is the model segment used in asset naming and in the benchmark configuration.

### Prompt and answer set

The generated answer set uses the prompt template:

`A {object_class} image in {theme.replace('_', ' ')} style.`

Each answer set contains one image per prompt and seed combination over the full grid of themes and objects. The evaluation semantics are defined over the receiver slice of that answer set: for a receiver `Y`, the relevant images are those whose prompt is meant to depict `Y`, and the classifier is scored against `Y` as the ground-truth class.

### Metrics

The benchmark uses classifier-based recognition metrics:

- `accuracy`: fraction of receiver images assigned to the receiver class.
- `target_probability`: the mean softmax probability assigned to the receiver class.
- `accuracy_diff`: the difference between a given run and the baseline.
- `target_probability_diff`: the difference between a given run and the baseline.

The higher-level aggregate metrics used later in the pipeline are UA, IRA, and CRA, computed over emitter rows and the corresponding receiver slices.

## Artifact layout

The package uses the shared artifact cascade:

1. local cache
2. HuggingFace-hosted artifact
3. compute-from-scratch

The main u-care artifacts are:

- entity metadata
- baseline accuracy metadata
- per-pair interference metadata
- per-entity aggregated metadata
- generated answer-set folders

The storage behavior is implemented through the shared artifact base class so that the package remains interoperable with the rest of the library.

## Uploading completed image assets

The Hugging Face dataset repository is `LeonardoBenitez/u-care`. The local `assets/`
tree mirrors its remote paths. Reference images are uploaded to
`datasets/reference/`; baseline images use `datasets/generated_baseline_sd_style50/`;
and each unlearned answer set uses its existing
`datasets/generated_{emitter}_{method}_sd_style50/` directory name.

Preview the upload without network access:

```powershell
python -m vision_unlearning.benchmarks.u_care.upload_assets --dry-run
```

After setting `HF_TOKEN`, upload the discovered reference, baseline, and generated
answer-set folders:

```powershell
python -m vision_unlearning.benchmarks.u_care.upload_assets
```

Full unlearned model checkpoints under `assets/models/` are intentionally excluded;
the benchmark plan treats them as reproducible intermediate artifacts. Use
`--generated-folder` repeatedly when publishing only selected answer sets.

## Implementation notes

The package is intentionally split into the same layers as I-CARE:

- `configuration.py` defines the typed registries and the entity vocabulary.
- `metadata.py` defines the metadata artifacts used by the evaluation pipeline.
- `generated_dataset.py` defines the answer-set artifact backed by generated image folders.
- `metrics/image.py` provides the shared classifier metric used by the benchmark.

The package is designed to be benchmark-agnostic in its shared code paths: the benchmark-specific lists and labels are provided by u-care configuration rather than hard-coded inside the generic metric or artifact logic.

## Stage 4 metric and artifact contract

Phase 0 is now the implementation contract for UCE Stage 4:

- **Figure 6 matrix:** 70 emitter rows by 71 receiver columns. The emitter axis uses `UNLEARNABLE_ENTITIES`; the receiver axis uses `ENTITIES`; `Seed_Images` remains a receiver column. The matrix uses pair-level `accuracy` fractions, with `None` for a missing emitter/receiver value.
- **Table 2 summary:** two domain rows for each method: `style` and `object`. UA, IRA, and CRA are fractions; published plots may display percentages. Table 2 efficiency/FID/storage fields use documented units and remain `None` until measured.
- **FID:** two per-emitter values are required: `FID_combining_5_seeds` combines all five seeds, and `FID_averaging_5_seeds` averages the five individual seed values. Seed values and protocol version are retained as provenance. The 182.01 published comparison uses a configurable absolute tolerance of 1.0.
- **FID population:** forgotten-emitter generated and real images are excluded from both populations. `issue.md` is authoritative for image selection and forgotten-entity exclusion.
- **Runtime:** actual UCE unlearning wall-clock measurements provide mean, total, and median runtime in seconds. Per-emitter runtime is never inferred from generation time.
- **Peak memory:** actual peak GPU memory is recorded in bytes. Domain and method summaries use simple arithmetic means over available emitters.
- **Storage:** the storage metric counts only full UCE-unlearned UNet weights, in GB. Compact UCE `to_k`/`to_v` checkpoints are separate later-publication artifacts and are not included.
- **FID/Table 2 aggregation:** method/domain FID and efficiency values use simple arithmetic averages over available emitters in that domain. The overall publishable method value averages all 70 emitters.
- **Baseline:** report 98.58% for the 50 unlearnable style emitters and 96.69% for all 51 style receivers, with `Seed_Images` explicitly included only in the latter and in style IRA.

The resolved constants and Pydantic output models are in `stage4_contract.py`; canonical seeds, names, tolerance, matrix metric, and storage scope are also registered in `configuration.py`.