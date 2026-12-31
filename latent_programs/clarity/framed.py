"""One candidate using the original vocabulary with bounded scale and local shading."""

from clarity.controls import Control


class Framed(Control):
    def __init__(self):
        super().__init__(original=True)

    def compile(self, text, seed):
        p = super().compile(text, seed)
        p["version"] = "framed-1"
        for layer in p["layers"]:
            # No region covers more than 45% of the canvas along its longer side.
            scale = min(1.0, 0.45 / max(layer["size"]))
            layer["size"] = [s * scale for s in layer["size"]]
            layer["tint"] = "shaded"
        return p
