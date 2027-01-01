"""Source-free interface to the same dictionary and JS compiler as the planner."""

import base64
import json
import subprocess
from pathlib import Path

import numpy as np

from .catalog import DEFAULT, ROOT, compact


class Library:
    def __init__(self, path=DEFAULT):
        self.path = Path(path).resolve()
        self.data = json.loads(self.path.read_bytes())
        self.version = self.data["version"]
        self.concepts = self.data["concepts"]

    def _call(self, mode, **request):
        result = subprocess.run(
            ["node", str(ROOT / "shared_vocab/bridge.mjs"), str(self.path)],
            input=compact({"mode": mode, **request}),
            capture_output=True,
            check=False,
            text=True,
        )
        if result.returncode:
            error = next(
                (l for l in result.stderr.splitlines() if l.startswith("Error:")),
                result.stderr,
            )
            raise ValueError(error)
        return result.stdout

    def plan(self, prompt, seed=2, *, planner="adaptive"):
        return json.loads(self._call("plan", prompt=prompt, seed=seed, planner=planner))

    def expand(self, latent):
        return json.loads(self._call("expand", latent=latent))

    def describe(self, latent):
        return json.loads(self._call("describe", latent=latent))

    def roles(self):
        return json.loads(self._call("roles"))

    def resolve(self, latent, selector):
        return json.loads(self._call("resolve", latent=latent, selector=selector))

    def edit(self, latent, selector, **changes):
        return json.loads(
            self._call("edit", latent=latent, selector=selector, changes=changes)
        )

    def rows(self, include_parts=True):
        for concept, c in self.concepts.items():
            for kind, program in c["variants"].items():
                # Motifs are assessed only on the residual after ordinary matching.
                if kind == "motif":
                    continue
                row = {"concept": concept, "variant": kind}
                yield row
                if include_parts:
                    for part in program.get("parts", {}):
                        if part == "head" or part.endswith("_head"):
                            yield {**row, "part": part}

    def index(self, side=80, cache=True):
        # Disposable lookup cache, never required to replay an instance.
        rows = list(self.rows())
        dest = ROOT / "cache/shared_vocab" / f"{self.version}-{side}.npz"
        if cache and dest.exists():
            with np.load(dest) as f:
                if f["rows"].item() == compact(rows):
                    return rows, f["views"]
        lines = self._call(
            "index", rows=[{**r, "size": 230} for r in rows], size=side
        ).splitlines()
        views = np.stack(
            [
                np.frombuffer(base64.b64decode(json.loads(line)), np.uint8).reshape(
                    side, side, 4
                )
                for line in lines
            ]
        )
        assert len(rows) == len(views)
        if cache:
            dest.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(dest, views=views, rows=compact(rows))
        return rows, views
