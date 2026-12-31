"""Editable 2D rigs for quantized actor programs. No additional training."""

from copy import deepcopy

import numpy as np

from actions.context import predict
from actions.model import ActionModel
from actions.rules import features
from articulation.kinematics import rotate, solve
from articulation.partition import partition
from articulation.skin import deform
from articulation.transfer import transfer


def layer(program, slot):
    found = [r for r in program["layers"] if r.get("slot") == slot]
    if len(found) != 1:
        raise ValueError(f"requires a single {slot} slot")
    return found[0]


def world(actor, xy, shape):
    return np.array(actor["center"]) + (np.asarray(xy) / shape - 0.5) * actor["size"]


class RigModel(ActionModel):
    def __init__(self):
        super().__init__()
        self._owners = {}

    def shape(self, key):
        h, w = self.bank["cactor-" + key].shape[:2]
        return np.array([4 * w, 4 * h])

    def source(self, key):
        p = np.array(self.actors[key]["pose"], float)
        p[:, :2] *= self.shape(key)
        return p

    def ownership(self, key):
        if key in self._owners:
            return self._owners[key]
        w, h = self.shape(key)
        mask = np.unpackbits(self.bank["mactor-" + key]).reshape(h, w).astype(bool)
        self._owners[key] = partition(mask, self.source(key))
        return self._owners[key]

    def pose(self, program):
        person = layer(program, "actor")
        if "rig" in program:
            return np.array(program["rig"]["target"], float)
        return self.source(person["annotation"].removeprefix("actor-"))

    def _edit(self, program, target, command):
        p = deepcopy(program)
        ops = p.get("rig", {}).get("operations", [])
        p["rig"] = {"operations": [*ops, command], "target": target.tolist()}
        # Manual edits keep the object's previous world position unless explicitly moved.
        p["rig"]["object_control"] = "fixed"
        return p

    def turn(self, program, joint, degrees):
        pose = rotate(self.pose(program), joint, degrees)
        return self._edit(
            program,
            pose,
            {"op": "turn", "joint": int(joint), "degrees": float(degrees)},
        )

    def reach(self, program, tip, xy, bend=None):
        pose = solve(self.pose(program), tip, xy, bend)
        return self._edit(
            program,
            pose,
            {"op": "reach", "tip": int(tip), "xy": list(map(float, xy)), "bend": bend},
        )

    def place(self, program, xy):
        if np.shape(xy) != (2,) or not np.isfinite(xy).all():
            raise ValueError("expected finite canvas (x, y)")
        p = deepcopy(program)
        layer(p, "object")["center"] = list(map(float, xy))
        p["placement"] = {"manual_center": list(map(float, xy))}
        if "rig" in p:
            p["rig"]["object_control"] = "manual"
        return p

    def change_action(self, program, verb):
        """Keep both texture IDs and the camera fixed. Borrow directions only."""
        actor = layer(program, "actor")
        obj = layer(program, "object")
        key = actor["annotation"].removeprefix("actor-")
        role = self.role(verb, obj["label"])
        choices = {
            k: self.source(k)
            for k in self.rules[role]["actors"]
            if self.actors[k]["image"] not in (actor["image"], obj["image"])
        }
        target, trace = transfer(self.pose(program), choices)
        p = self._edit(
            program, target, {"op": "transfer", "verb": verb, "trace": trace}
        )
        p["role"] = role
        p["mode"] = "pose_transfer"
        p["actor_in_role_library"] = key in self.rules[role]["actors"]
        p["rig"]["object_control"] = "rule"
        dimensions = self.shape(key)
        norm = target.copy()
        norm[:, :2] /= dimensions
        f = features(norm, self.actors[key]["aspect"])
        center, ratio, parts = predict(self.context, role, obj["label"], f)
        layer(p, "object")["center"] = (
            np.array(actor["center"]) + center * max(actor["size"])
        ).tolist()
        p["placement"] = {
            "parts": parts,
            "relative_center": center.tolist(),
            "predicted_ratio": ratio,
            "size_ratio": max(obj["size"]) / max(actor["size"]),
        }
        return p

    def decode_layer(self, layer):
        if "_surface" in layer:
            return layer["_surface"]
        return super().decode_layer(layer)

    def render(self, program):
        if "rig" not in program:
            return super().render(program)
        p = deepcopy(program)
        actor = layer(p, "actor")
        key = actor["annotation"].removeprefix("actor-")
        original = self.source(key)
        target = self.pose(p)
        if np.array_equal(original, target):
            return super().render(p)
        rgba = self.decode_layer(actor)
        patch, offset = deform(rgba, self.ownership(key), original, target)
        # Expand the native texture around the original origin for limbs
        # extending past the crop. The world transform stays unchanged.
        size = np.asarray(actor["size"])
        pixel_scale = size / rgba.size
        upper = np.asarray(actor["center"]) - size / 2
        actor["center"] = (
            upper + (np.array(offset) + np.array(patch.size) / 2) * pixel_scale
        ).tolist()
        actor["size"] = (np.asarray(patch.size) * pixel_scale).tolist()
        actor["_surface"] = patch
        return super().render(p)
