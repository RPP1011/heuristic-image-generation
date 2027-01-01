"""Shared, object-relative stripe material. See docs/patterns.mjs for JS."""

import math

import numpy as np


def pattern_for(scene, surface):
    groups = scene["groups"]
    name = surface["parent"]
    if "pattern" in surface:
        binding = surface["pattern"]
    else:
        # The visibility pass already checked this ancestry for cycles.
        while name is not None and "pattern" not in groups[name]:
            name = groups[name].get("parent")
        if name is None:
            return None
        binding = groups[name]["pattern"]
    if binding is None:
        return None
    if isinstance(binding, str):
        binding = {"use": binding}
    if not isinstance(binding, dict) or set(binding) - {
        "use",
        "angle",
        "pitch",
        "phase",
        "bend",
    }:
        raise ValueError("Invalid pattern binding")
    key = binding.get("use")
    patterns = scene.get("patterns", {})
    if (
        not isinstance(key, str)
        or not isinstance(patterns, dict)
        or key not in patterns
    ):
        raise ValueError(f"Unknown pattern {key}")
    definition = patterns[key]
    if not isinstance(definition, dict) or definition.get("type") != "stripes":
        raise ValueError("Expected a stripes pattern")
    p = {"duty": 0.5, "angle": 0, "phase": 0, "bend": 0, **definition, **binding}
    color = p.get("color")
    if (
        not isinstance(color, list)
        or len(color) != 3
        or not all(
            type(x) in (int, float) and math.isfinite(x)
            for x in [
                p.get("pitch"),
                p["duty"],
                p["angle"],
                p["phase"],
                p["bend"],
                *color,
            ]
        )
        or p["pitch"] <= 0
        or not 0 < p["duty"] < 1
        or min(color) < 0
        or max(color) > 255
    ):
        raise ValueError("Invalid stripes pattern")
    if "section" in surface:
        raise ValueError("A pattern requires a base tone")
    return p, groups[name]["pivot"]


def coverage(pattern, xy, step):
    p, pivot = pattern
    duty, span = p["duty"], step / p["pitch"]
    if span > 1024:
        return np.full(len(xy), duty)
    x, y = (xy - pivot).T
    angle = math.radians(p["angle"])
    s, c = math.sin(angle) / p["pitch"], math.cos(angle) / p["pitch"]
    t = x * s + y * c + p["phase"] + duty / 2
    if p["bend"]:
        t += p["bend"] * np.sin((x * c - y * s) * np.pi / 2)
    if span < 1e-7:
        return (t - np.floor(t) < duty).astype(float)

    def integral(u):
        n = np.floor(u)
        return n * duty + np.minimum(u - n, duty)

    return np.clip((integral(t + span / 2) - integral(t - span / 2)) / span, 0, 1)
