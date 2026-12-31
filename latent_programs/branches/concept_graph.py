"""Recover reusable definitions and named occurrences from an image or inspector export."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from assembly.slots import Concept, Slot, expand
from branches.editor import Edit, render
from branches.tree import group


class ImageGraph:
    """Intern exact compositions. Keep all color and gain values on occurrences."""

    def __init__(self, grid, children):
        if (
            grid.shape != (32, 32, 5)
            or grid.dtype != np.uint8
            or np.any(grid[:, :, :3] > 31)
            or np.any(grid[:, :, 4] > 15)
        ):
            raise ValueError("invalid grid")
        self.book = np.load("run/book.npy")
        if (
            children.shape != (1023, 2)
            or children.dtype.kind not in "iu"
            or not np.array_equal(np.sort(children.ravel()), np.arange(2046))
            or np.any(children >= np.arange(1024, 2047)[:, None])
        ):
            raise ValueError("invalid merge tree")
        self.definitions = {}
        self.instances = {}
        cells = grid.reshape(-1, 5)
        types = []
        origin = []
        signatures = {}
        branches = []
        for i, (_, _, _, pattern, _) in enumerate(cells):
            k = int(pattern)
            self.definitions[k] = Concept(
                k,
                (),
                (),
                {"gain": "instance"},
                {"book": "run/book.npy", "pattern": k, "rgb5": "instance"},
                {"operation": "decode cell"},
            )
            types.append(k)
            origin.append(np.array([i % 32, i // 32]))
        for a, b in children:
            # Canonical spatial order, independent of merge creation order.
            a, b = sorted((int(a), int(b)), key=lambda i: tuple(origin[i][::-1]))
            offset = tuple((origin[b] - origin[a]).tolist())
            sig = (types[a], types[b], offset)
            k = signatures.setdefault(sig, 256 + len(signatures))
            self.definitions[k] = Concept(
                k,
                (Slot(types[a], 0), Slot(types[b], 1)),
                (offset,),
                {},
                {},
                {"operation": "union", "source": "exact merge"},
            )
            types.append(k)
            origin.append(origin[a])
            branches.append((a, b))
        self.root = types[-1]

        def register(i, path):
            attr = {"node": i, "type": types[i]}
            if i < 1024:
                attr.update(rgb5=cells[i, :3].tolist(), gain=int(cells[i, 4]))
            self.instances[path] = attr
            if i >= 1024:
                for role, c in enumerate(branches[i - 1024]):
                    register(c, path + (role,))

        register(2046, ())
        self.start = origin[-1]
        np.testing.assert_array_equal(self.grid(), grid)

    def grid(self, *, path=None, type_id=None, delta=(0, 0, 0)):
        if path is not None and type_id is not None:
            raise ValueError("choose a path or a type")
        if path is not None and tuple(path) not in self.instances:
            raise KeyError(path)
        if type_id is not None and type_id not in self.definitions:
            raise KeyError(type_id)
        out = np.zeros((32, 32, 5), np.uint8)
        written = np.zeros((32, 32), bool)
        locations = {(): self.start}
        selected = set()
        for addr, c in expand(self.definitions, self.root):
            at = locations[addr]
            if (
                (path is not None and addr == tuple(path))
                or c.id == type_id
                or (addr and addr[:-1] in selected)
            ):
                selected.add(addr)
            if c.children:
                locations[addr + (0,)] = at
                locations[addr + (1,)] = at + c.relationships[0]
                continue
            x, y = at
            if not 0 <= x < 32 or not 0 <= y < 32 or written[y, x]:
                raise ValueError("overlap or off-grid primitive")
            written[y, x] = True
            item = self.instances[addr]
            color = np.array(item["rgb5"], int)
            if addr in selected:
                color = color + np.asarray(delta, int)
            out[y, x] = [*color.clip(0, 31), c.appearance["pattern"], item["gain"]]
        if not written.all():
            raise ValueError("incomplete expansion")
        return out

    def describe(self):
        counts = Counter(i["type"] for i in self.instances.values())
        return {
            "root": self.root,
            "origin": self.start.tolist(),
            "definitions": [asdict(c) for c in self.definitions.values()],
            "occurrences": [{"path": list(k), **v} for k, v in self.instances.items()],
            "repeated_composites": {
                k: n for k, n in counts.items() if k >= 256 and n > 1
            },
        }


def compile_input(path):
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        raw = np.asarray(data["grid"])
        if raw.dtype.kind not in "iu" or raw.min() < 0 or raw.max() > 255:
            raise ValueError("invalid codes")
        grid = raw.astype("u1").reshape(32, 32, 5)
        children = np.asarray(data["children"])
        with np.load("run/branch_affinity.npz") as w:
            expected = group(grid, np.load("run/book.npy"), w, "color")
        np.testing.assert_array_equal(children, expected)
        return ImageGraph(grid, children)
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB").resize((128, 128), Image.Resampling.LANCZOS))
    editor = Edit.encode(rgb)
    return ImageGraph(editor.base.decode(), editor.base.children)


def replay_edit(graph, state):
    """Resolve the selected occurrence in the reconstructed graph."""
    paths = {v["node"]: path for path, v in graph.instances.items()}
    path = paths[state["selection"]]
    selected = (
        {"type_id": graph.instances[path]["type"]}
        if state["shared"]
        else {"path": path}
    )
    return render(graph.grid(**selected, delta=state["tint_rgb5"]), graph.book)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--out", type=Path, default=Path("cache/branches/graph"))
    args = p.parse_args()
    g = compile_input(args.input)
    report = g.describe()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "graph.json").write_text(
        json.dumps(report, separators=(",", ":")) + "\n"
    )
    Image.fromarray(render(g.grid(), g.book)).save(args.out / "replay.png")
    if args.input.suffix == ".json":
        state = json.loads(args.input.read_text())
        if "selection" in state:
            Image.fromarray(replay_edit(g, state)).save(args.out / "edited.png")
    print(len(g.definitions), len(g.instances), len(report["repeated_composites"]))


if __name__ == "__main__":
    main()
