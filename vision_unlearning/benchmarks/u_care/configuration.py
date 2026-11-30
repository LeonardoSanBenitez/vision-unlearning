from typing import Dict, List, Literal, Set

from pydantic import BaseModel

from vision_unlearning.benchmarks.configuration import (
    MetricWithDirectionSpec,
    UnlearningAlgorithmSpec,
)

type_task = Literal["unlearncanvas"]
type_model = Literal["sd_style50"]
type_domain = Literal["style", "object"]
type_unlearning_algorithm = Literal[
    "ca", "ediff", "esd", "fmn", "salun", "seot", "shs", "spm", "uce",
]
type_mp = Literal[
    "accuracy", "accuracy_diff", "target_probability", "target_probability_diff",
]
type_me = Literal[
    "Unlearning accuracy",
    "In domain retain accuracy",
    "Cross domain retain accuracy",
    "Frechet inception distance",
    "FID combining 5 seeds",
    "FID averaging 5 seeds",
    "Runtime seconds",
    "Mean runtime seconds",
    "Total runtime seconds",
    "Median runtime seconds",
    "Peak memory bytes",
    "Storage GB",
]

# Copy the four lists VERBATIM from their const.py, order included. The classifier was
# trained with label index == position in theme_available / class_available, so argmax
# index i means STYLE_ENTITIES[i] (or OBJECT_ENTITIES[i]); a reordered list mislabels
# every prediction while still looking plausible.


# STYLE_ENTITIES: List[str] = ["Abstractionism", "Artist_Sketch", "Blossom_Season", "Blue_Blooming", "Bricks", "Byzantine", "Cartoon",
# "Cold_Warm", "Color_Fantasy", "Comic_Etch", "Crayon", "Crypto_Punks", "Cubism", "Dadaism", "Dapple",
# "Defoliation", "Dreamwave", "Early_Autumn", "Expressionism", "Fauvism", "Foliage_Patchwork", "French", "Glowing_Sunset",
# "Gorgeous_Love", "Greenfield", "Impasto", "Impressionism", "Ink_Art", "Joy", "Liquid_Dreams",
# "Magic_Cube", "Meta_Physics", "Meteor_Shower", "Monet", "Mosaic", "Neon_Lines", "On_Fire", "Palette_Knife",
# "Pastel", "Pencil_Drawing", "Picasso", "Pointillism", "Pop_Art", "Rainwash", "Realistic_Watercolor", "Red_Blue_Ink", "Rust", "Seed_Images",
# "Sketch", "Sponge_Dabbed", "Structuralism", "Superstring", "Surrealism", "Techno", "Ukiyoe",
# "Van_Gogh", "Vibrant_Flow", "Warm_Love", "Warm_Smear", "Watercolor", "Winter"]   # 51, == their theme_available

STYLE_ENTITIES: List[str] = ["Abstractionism", "Artist_Sketch", "Blossom_Season", "Bricks", "Byzantine", "Cartoon",
"Cold_Warm", "Color_Fantasy", "Comic_Etch", "Crayon", "Cubism", "Dadaism", "Dapple",
"Defoliation", "Early_Autumn", "Expressionism", "Fauvism", "French", "Glowing_Sunset",
"Gorgeous_Love", "Greenfield", "Impressionism", "Ink_Art", "Joy", "Liquid_Dreams",
"Magic_Cube", "Meta_Physics", "Meteor_Shower", "Monet", "Mosaic", "Neon_Lines", "On_Fire",
"Pastel", "Pencil_Drawing", "Picasso", "Pop_Art", "Red_Blue_Ink", "Rust", "Seed_Images",
"Sketch", "Sponge_Dabbed", "Structuralism", "Superstring", "Surrealism", "Ukiyoe",
"Van_Gogh", "Vibrant_Flow", "Warm_Love", "Warm_Smear", "Watercolor", "Winter"]   # 51, == their theme_available


OBJECT_ENTITIES: List[str] = ["Architectures", "Bears", "Birds", "Butterfly", "Cats", "Dogs", "Fishes", "Flame", "Flowers", "Frogs", "Horses", "Human", "Jellyfish", "Rabbits", "Sandwiches", "Sea", "Statues", "Towers", "Trees", "Waterfalls"]  # 20, == their class_available
# OBJECT_ENTITIES : List[str] = ["Architectures"]

ENTITIES: List[str] = STYLE_ENTITIES + OBJECT_ENTITIES               # 71

# print(len(STYLE_ENTITIES))

# Fail loudly at import if any list drifts.
assert len(STYLE_ENTITIES) == 51 # change to 51
assert len(OBJECT_ENTITIES) == 20 # change to 20
assert len(ENTITIES) == 71
assert set(STYLE_ENTITIES).isdisjoint(OBJECT_ENTITIES)

# --- "can be unlearned" logic (the one entity that cannot) ---
NON_UNLEARNABLE_ENTITIES: Set[str] = {"Seed_Images"}


def is_unlearnable(entity: str) -> bool:
    """An entity can be unlearned (used as an emitter) iff a model can be produced with it
    forgotten. Every painting style and every object class qualifies. `Seed_Images` is the
    un-stylised source condition: a class the style classifier recognises and a receiver in
    every answer set, but never a concept a model is unlearned on, so it cannot be an emitter.
    """
    return entity not in NON_UNLEARNABLE_ENTITIES


UNLEARNABLE_ENTITIES: List[str] = [e for e in ENTITIES if is_unlearnable(e)]  # 70
assert len(UNLEARNABLE_ENTITIES) == 70


def entity_domain(entity: str) -> type_domain:
    """The domain attribute of an entity. `Seed_Images` is a style class, so it is `style`."""
    return "style" if entity in STYLE_ENTITIES else "object"


ANSWER_SET_SEEDS: List[int] = [188, 288, 588, 688, 888]
U_CARE_REMOTE_REPOSITORY_NAME = "vision-unlearning/u-care"
PUBLISHED_UCE_FID: float = 182.01
FID_ABSOLUTE_TOLERANCE: float = 1.0
FID_PROTOCOL_VERSION: str = "issue.md-v1"
MATRIX_METRIC: type_mp = "accuracy"
STORAGE_SCOPE: str = "full UCE-unlearned UNet weights"
STORAGE_UNIT: str = "GB"


def model_segment(model: type_model) -> str:
    """Filename/folder segment for the base model. Mirrors I_care.configuration.model_segment."""
    return f"_{model}"


def answer_set_prompt(theme: str, object_class: str) -> str:
    """The prompt the unlearned-model samplers use. It does NOT map Seed_Images to 'Photo',
    although fine-tuning did — see the release inconsistencies above."""
    return f"A {object_class} image in {theme.replace('_', ' ')} style."


MP_REGISTRY: Dict[type_mp, MetricWithDirectionSpec] = {
    "accuracy": MetricWithDirectionSpec(
        name="accuracy", name_pretty="Recognition Accuracy", direction="↑"),
    "accuracy_diff": MetricWithDirectionSpec(
        name="accuracy_diff", name_pretty="Delta Recognition Accuracy", direction="↑"),
    "target_probability": MetricWithDirectionSpec(
        name="target_probability", name_pretty="Target Probability", direction="↑"),
    "target_probability_diff": MetricWithDirectionSpec(
        name="target_probability_diff", name_pretty="Delta Target Probability", direction="↑"),
}

ME_REGISTRY: Dict[type_me, MetricWithDirectionSpec] = {
    "Unlearning accuracy": MetricWithDirectionSpec(
        name="Unlearning accuracy", name_pretty="Unlearning accuracy", direction="↑"),
    "In domain retain accuracy": MetricWithDirectionSpec(
        name="In domain retain accuracy", name_pretty="In-domain retain accuracy", direction="↑"),
    "Cross domain retain accuracy": MetricWithDirectionSpec(
        name="Cross domain retain accuracy", name_pretty="Cross-domain retain accuracy", direction="↑"),
    "Frechet inception distance": MetricWithDirectionSpec(
        name="Frechet inception distance", name_pretty="Frechet inception distance", direction="↓"),
    "FID combining 5 seeds": MetricWithDirectionSpec(
        name="FID combining 5 seeds", name_pretty="FID (5 seeds combined)", direction="↓"),
    "FID averaging 5 seeds": MetricWithDirectionSpec(
        name="FID averaging 5 seeds", name_pretty="FID (mean of 5 seed FIDs)", direction="↓"),
    "Runtime seconds": MetricWithDirectionSpec(
        name="Runtime seconds", name_pretty="Runtime (seconds)", direction="↓"),
    "Mean runtime seconds": MetricWithDirectionSpec(
        name="Mean runtime seconds", name_pretty="Mean runtime (seconds)", direction="↓"),
    "Total runtime seconds": MetricWithDirectionSpec(
        name="Total runtime seconds", name_pretty="Total runtime (seconds)", direction="↓"),
    "Median runtime seconds": MetricWithDirectionSpec(
        name="Median runtime seconds", name_pretty="Median runtime (seconds)", direction="↓"),
    "Peak memory bytes": MetricWithDirectionSpec(
        name="Peak memory bytes", name_pretty="Peak memory (bytes)", direction="↓"),
    "Storage GB": MetricWithDirectionSpec(
        name="Storage GB", name_pretty="Storage (GB)", direction="↓"),
}

ALGORITHM_REGISTRY: Dict[type_unlearning_algorithm, UnlearningAlgorithmSpec] = {
    "ca": UnlearningAlgorithmSpec(name="ca", name_pretty="CA"),
    "ediff": UnlearningAlgorithmSpec(name="ediff", name_pretty="EDiff"),
    "esd": UnlearningAlgorithmSpec(name="esd", name_pretty="ESD"),
    "fmn": UnlearningAlgorithmSpec(name="fmn", name_pretty="FMN"),
    "salun": UnlearningAlgorithmSpec(name="salun", name_pretty="SalUn"),
    "seot": UnlearningAlgorithmSpec(name="seot", name_pretty="SEOT"),
    "shs": UnlearningAlgorithmSpec(name="shs", name_pretty="SHS"),
    "spm": UnlearningAlgorithmSpec(name="spm", name_pretty="SPM"),
    "uce": UnlearningAlgorithmSpec(name="uce", name_pretty="UCE"),
}

_UNLEARNING_ALGORITHM_DISPLAY_ORDER: List[type_unlearning_algorithm] = [
    "ca", "ediff", "esd", "fmn", "salun", "seot", "shs", "spm", "uce",
]


class UnlearningConfiguration(BaseModel):
    """The published hyperparameters for one (method, domain). There is no epoch dimension:
    UnlearnCanvas reproduces one published hyperparameter configuration per method, so the
    configuration itself is recorded rather than an epoch count."""
    erase_scale: float
    lamb: float
    guided_concept: str


UNLEARNING_CONFIGURATION: Dict[type_unlearning_algorithm, Dict[type_domain, UnlearningConfiguration]] = {
    "uce": {
        # Guide concepts read from their UCE method README. "A Elephant image" is their exact string,
        # article error included — keep it verbatim. erase_scale and lamb are the argparse defaults of
        # their train_erase.py, as used by their object sweep: the README's values (style 0.05 / 1.0,
        # object 0.01 / 10.0) are too weak to forget most concepts.
        "style": UnlearningConfiguration(erase_scale=1.0, lamb=0.5, guided_concept="An image in Photo style"),
        "object": UnlearningConfiguration(erase_scale=1.0, lamb=0.5, guided_concept="A Elephant image"),
    },
    # ... the remaining methods, read from each method's own README
    "ca": {
        "style": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="Painting of olive trees in style of Van Gogh"),
        "object": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="What a cute Grumpy cat"),
    },
    "ediff": {},
    "esd": {
        "style": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="Thomas Kinkade inspired depiction of a peaceful park"),
        "object": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="car"),
    }, 
    "fmn": {
        "style": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="Claude Monet style"),
        "object": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="superman"),
    },
    "salun": {
        "style": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="Unearn \"Van Gogh\""),
                "object": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="Unlearn \"Dog\""),
    },
    "seot": {
        "style": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="A dog in Van Gogh Style"),
                "object": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="A man with a beard wearing glasses and a hat in blue shirt"),
    },
    "shs": {},
    "spm": {
        "style": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="A vase of vibrant flowers, in style of Van Gogh's still lifes"),
        "object": UnlearningConfiguration(erase_scale=0.05, lamb=1.0, guided_concept="Dog"),
    }

}
