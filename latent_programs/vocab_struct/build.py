"""Extract standalone, editable subjects from existing scene programs."""

import json
from copy import deepcopy
from pathlib import Path

from dream_sample.generate import draw_scene
from teal_study.portrait import make as portrait

ROOT = Path(__file__).resolve().parent.parent
PANDA = ROOT / "run/vocab_struct/red_panda.json"


def extract(scene, root, exclude=()):
    """Keep a complete subtree in local coordinates, excluding named child branches."""
    groups = scene["groups"]
    if root == "world" or root not in groups or root in exclude:
        raise ValueError(f"Invalid subject root {root!r}")
    names = {root}
    while True:
        descendants = {
            name for name, group in groups.items() if group.get("parent") in names and name not in exclude
        }
        if descendants <= names:
            break
        names.update(descendants)
    # Replacing the ancestor transform with identity preserves each rest frame.
    selected = {"world": {"pivot": [128, 128]}}
    for name, group in groups.items():
        if name in names:
            selected[name] = deepcopy(group)
    selected[root]["parent"] = "world"
    surfaces = {}
    for name, obj in scene["surfaces"].items():
        if obj["parent"] in names:
            surface = deepcopy(obj)
            if "shadow_from" in surface:
                if surface["shadow_from"] in names:
                    raise ValueError(f"Internal shadow on {name} needs an explicit rendering policy")
                del surface["shadow_from"]
                surface["tone"].pop("contact", None)
            if "section" in surface:
                raise ValueError(f"Section surface {name} cannot be detached")
            surfaces[name] = surface
    if not surfaces:
        raise ValueError(f"No geometry for {root}")
    part = {"groups": selected, "surfaces": surfaces}
    # Only bring along material records that the retained geometry uses.
    uses = set()
    for group in [*selected.values(), *surfaces.values()]:
        pattern = group.get("pattern")
        if pattern is not None:
            uses.add(pattern["use"] if isinstance(pattern, dict) else pattern)
    if uses:
        part["patterns"] = {key: deepcopy(scene["patterns"][key]) for key in sorted(uses)}
    return part


def from_file(path, root, exclude=()):
    return extract(json.loads((ROOT / path).read_bytes()), root, exclude)


# (concept id, aliases, archive, root group, omitted child branches)
RECIPES = [
    ("cat", ["cat", "cats", "tabby", "tabby cat", "tabby cats"], "tabby", "cat", ()),
    ("zebra", ["zebra", "zebras"], "stripe_pattern", "zebra", ()),
    ("spoon", ["spoon", "spoons"], "dream_manual/7", "spoon", ()),
    ("castle", ["castle", "castles"], "dream_manual/3", "castle", ()),
    ("bus", ["bus", "buses"], "folio/bus", "bus", ()),
    ("soup", ["soup", "soups", "bowl of soup", "bowls of soup"], "folio/soup", "bowl", ()),
    (
        "dinghy",
        ["dinghy", "dinghies", "rowboat", "rowboats"],
        "folio/boat",
        "dinghy",
        ("float", "gull_1", "gull_2", "gull_3", "gull_4"),
    ),
    ("snowboarder", ["snowboarder", "snowboarders"], "folio/jump", "rider", ()),
    ("bird", ["bird", "birds", "shorebird", "shorebirds"], "inverse_probe/shore", "bird", ()),
    (
        "airplane",
        ["airplane", "airplanes", "plane", "planes", "aeroplane", "aeroplanes"],
        "semantic_fit/teachers/12138",
        "airplane",
        (),
    ),
    ("pizza", ["pizza", "pizzas"], "semantic_fit/teachers/15203", "pizza", ()),
    ("giraffe", ["giraffe", "giraffes"], "semantic_fit/teachers/68203", "giraffe", ()),
    ("clock", ["clock", "clocks"], "semantic_fit/teachers/15073", "clock", ()),
    (
        "laptop",
        ["laptop", "laptops", "laptop computer", "laptop computers"],
        "semantic_fit/teachers/20481",
        "laptop",
        (),
    ),
    ("man", ["man", "men"], "dream_manual/5", "left", ()),
    (
        "pendant_lamp",
        ["pendant lamp", "pendant lamps", "hanging lamp", "hanging lamps"],
        "dream_manual/5",
        "pendant_148",
        (),
    ),
    ("latte", ["latte", "lattes", "cappuccino", "cappuccinos"], "dream_manual/5", "latte_0", ()),
    ("branch", ["branch", "branches", "tree branch", "tree branches"], "dream_manual/6", "branch", ()),
    ("poppy", ["poppy", "poppies"], "dream_manual/8", "poppy", ()),
    ("jacket", ["jacket", "jackets", "leather jacket", "leather jackets"], "dream_manual/1", "jacket", ()),
    ("buoy", ["buoy", "buoys"], "folio/boat", "float", ()),
]


def authored():
    # The earlier authoring modules are already in the repository. Build
    # their views at fixed parameters rather than parsing a new caption.
    defaults = {"family": "portrait", "glasses": False, "braid": False, "shag": False, "lamp": False}
    for name, aliases, root, spec in [
        (
            "glasses",
            ["glasses", "eyeglasses", "spectacles"],
            "spectacles",
            {**defaults, "view": "front", "glasses": True},
        ),
        (
            "lamp",
            ["lamp", "lamps", "table lamp", "table lamps"],
            "lamp",
            {**defaults, "view": "profile", "lamp": True},
        ),
        (
            "teacup",
            ["teacup", "teacups", "tea cup", "tea cups"],
            "vessel",
            {"family": "pottery", "drink": "tea", "steam": False, "leaves": False, "inscription": ""},
        ),
    ]:
        yield (
            name,
            {
                "aliases": aliases,
                "source": f"dream_sample.{spec['family']}, seed 2024#{root}",
                "scene": extract(draw_scene(spec, 2024), root),
            },
        )


def entries():
    """One independently editable, background-free view per subject."""
    records = {
        "red_panda": {
            "aliases": ["red panda", "red pandas"],
            "source": "teal_study.pandas guided red panda, right subtree",
            "scene": json.loads(PANDA.read_bytes()),
        },
        "woman": {
            "aliases": ["woman", "women", "portrait", "portraits", "person", "people"],
            "source": "teal_study.portrait.make, woman subtree",
            "scene": extract(portrait(), "woman"),
        },
    }
    for name, aliases, archive, root, exclude in RECIPES:
        path = f"run/{archive}/scene.json"
        records[name] = {
            "aliases": aliases.copy(),
            "source": path + "#" + root,
            "scene": from_file(path, root, exclude),
        }
    records.update(authored())
    return records
