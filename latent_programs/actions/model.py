"""Compose a quantized actor and a separate object's codes using learned rules."""

import json
from copy import deepcopy

import numpy as np

from actions.context import CONTEXT, predict
from actions.fit import BANK, INDEX
from actions.language import parse
from actions.rules import features
from regions.model import RegionModel


def pair_layout(aspects, center, ratio):
    """Fit two rectangles in a square while preserving relative size and offset."""
    shapes = np.array([[min(a, 1), min(1 / a, 1)] for a in aspects])
    shapes[1] *= ratio
    centers = np.array([[0.0, 0.0], center])
    lo = np.min(centers - shapes / 2, axis=0)
    hi = np.max(centers + shapes / 2, axis=0)
    zoom = 0.84 / (hi - lo).max()
    return ((centers - (hi + lo) / 2) * zoom + 0.5).tolist(), (shapes * zoom).tolist()


class ActionModel(RegionModel):
    def __init__(self):
        super().__init__()
        doc = json.loads(INDEX.read_text())
        self.context = json.loads(CONTEXT.read_text())
        self.actors = doc["library"]
        self.rules = doc["actions"]
        self.verbs = sorted({k.split("/")[0] for k in self.rules})
        with np.load(BANK) as bank:
            for k in bank.files:
                self.bank[k[0] + "actor-" + k[1:]] = bank[k]

    def role(self, verb, noun):
        choices = [k for k in self.rules if k.split("/")[0] == verb]
        if not choices:
            raise ValueError("unknown action")
        return max(
            choices,
            key=lambda k: (self.rules[k]["objects"].get(noun, 0), self.rules[k]["n"]),
        )

    def compose(self, person, thing, verb, seed, mode="combined"):
        person, thing = deepcopy(person), deepcopy(thing)
        noun = thing["label"]
        role = self.role(verb, noun)
        actor = self.actors[person["annotation"].removeprefix("actor-")]
        f = features(actor["pose"], actor["aspect"])
        center, ratio, parts = predict(self.context, role, noun, f)
        if mode == "action":
            center = np.asarray(self.rules[role]["center"])
            ratio = self.rules[role]["scale"]
            parts = [
                {
                    "context": role,
                    "weight": 1.0,
                    "anchor": "box",
                    "center": center.tolist(),
                }
            ]
        elif mode != "combined":
            raise ValueError("unknown placement method")
        layers = [person, thing]
        aspects = []
        for layer in layers:
            h, w = self.bank["c" + str(layer["annotation"])].shape[:2]
            aspects.append(w / h)
        centers, sizes = pair_layout(aspects, center, ratio)
        for layer, xy, wh in zip(layers, centers, sizes):
            layer.update(center=xy, size=wh)
        # Fixed occlusion heuristic. Large objects go behind the actor.
        if ratio >= 0.65:
            layers.reverse()
        return {
            "version": "interaction-1",
            "resolution": 1024,
            "background": 213,
            "seed": int(seed),
            "layers": layers,
            "role": role,
            "mode": mode,
            "actor_in_role_library": person["annotation"][6:]
            in self.rules[role]["actors"],
            "placement": {
                "parts": parts,
                "relative_center": center.tolist(),
                "size_ratio": ratio,
            },
        }

    def compile(self, text, seed=0):
        query = parse(text, self.classes, self.verbs)
        if not query or query["actor"] != "person":
            return super().compile(text, seed)
        role = self.role(query["verb"], query["object"])
        people = self.rules[role]["actors"]
        if not people:
            return super().compile(text, seed)
        # The noun's draw is independent of the verb. Keep source photos disjoint.
        options = self.classes[query["object"]]
        obj = options[seed % len(options)]
        candidates = [k for k in people if self.actors[k]["image"] != obj["image"]]
        if not candidates:
            raise ValueError("No independent actor source for this object")
        actor = candidates[seed % len(candidates)]
        first = {
            "annotation": "actor-" + actor,
            "image": self.actors[actor]["image"],
            "label": "person",
            "slot": "actor",
            "color": query["actor_color"],
            "flip": False,
        }
        second = {
            "annotation": obj["annotation"],
            "image": obj["image"],
            "label": query["object"],
            "slot": "object",
            "color": query["object_color"],
            "flip": False,
        }
        return self.compose(first, second, query["verb"], seed)

    def retarget(self, program, verb, mode="combined"):
        """Freeze both appearance IDs, including the pose. Recompute placement only."""
        if program["version"] != "interaction-1":
            raise ValueError("expected a two-role action program")
        slots = {layer["slot"]: layer for layer in program["layers"]}
        return self.compose(
            slots["actor"], slots["object"], verb, program["seed"], mode
        )
