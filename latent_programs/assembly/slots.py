"""Typed composition over exact-box codes. Run with python -m assembly.slots."""

import json
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .local import FILE, Local
from .part_edit import connections
from .part_words import HALF_EXTENTS
from .range_program import decode
from .range_words import pack, unpack
from .rotor import pack_rotation, unpack_rotation


@dataclass(frozen=True)
class Slot:
    type: int
    role: int


@dataclass(frozen=True)
class Concept:
    id: int
    children: tuple[Slot, ...]
    relationships: tuple
    variations: dict
    appearance: dict
    expansion_rules: dict


@dataclass(frozen=True)
class Occurrence:
    path: tuple[int, ...]
    type: int
    address: int
    bounds: tuple[int, ...]
    pivot: tuple[float, ...]
    gap: float


def expand(definitions, root):
    """One address per occurrence. Never deduplicate repeated child types."""

    def visit(key, path, stack):
        if key in stack:
            raise ValueError("recursive cycle with no stopping rule")
        node = definitions[key]
        if node.id != key or len({s.role for s in node.children}) != len(node.children):
            raise ValueError("inconsistent ID or repeated role")
        yield path, node
        for slot in node.children:
            yield from visit(slot.type, path + (slot.role,), stack + (key,))

    return list(visit(root, (), ()))


def arrangement(records):
    # Place comparable boxes in the existing coarse program coordinate system.
    center = (records[:, :3] + records[:, 3:6]) // 2
    span = records[:, 3:6] - records[:, :3] + 1
    extent = np.abs(span[:, :, None] - HALF_EXTENTS * 32).argmin(-1)
    return np.column_stack([center, extent, records[:, -1]])


def contexts(arr):
    """Parent chosen from box area alone. Child identity cannot affect the context."""
    span = HALF_EXTENTS[arr[:, 3:6]]
    root = int((span * np.roll(span, 1, axis=1)).sum(1).argmax())
    for i, r in enumerate(arr):
        if i == root:
            continue
        offset = r[:3] - arr[root, :3]
        axis = int(np.abs(offset).argmax())
        role = (int(r[3:6].argmax()), axis, int(np.sign(offset[axis])))
        yield i, root, role, int(r[-1])


class Frequencies:
    """Read counts from frozen stored codes, with no source or category lookup."""

    def __init__(self, index):
        self.counts = Counter()
        self.rows = {}
        for w in index.astype(int):
            a = w[:, [0, 1, 2, 3, 4, 5, 7]]
            for _, root, role, y in contexts(a):
                self.counts[y] += 1
                for key in (role, (int(a[root, -1]), *role)):
                    self.rows.setdefault(key, Counter())[y] += 1

    @staticmethod
    def vector(row):
        return np.array([row.get(k, 0) for k in range(64)], float)

    def query(self, parent, role):
        p = self.vector(self.counts) + 1
        base = p / p.sum()
        out = {"global": base}
        for name, key in (("geometry", role), ("parent", (parent, *role))):
            p = self.vector(self.rows.get(key, {})) + 20 * out[list(out)[-1]]
            out[name] = p / p.sum()
        return out


class Graph:
    """All leaves use the same learned bank. Scene-local composites may own geometry."""

    def __init__(self, model, code, freq=None):
        self.model = model
        records, self.mode = unpack(code)
        xyz, ids = decode(model, code)
        root, links = connections(xyz, ids)
        self.root_address = root
        self.links = links
        self.definitions = {}
        self.occurrences = {}

        def add(i, path):
            children = sorted(e["child"] for e in links if e["parent"] == i)
            # Roles here are input addresses. They are stable over this graph's edits.
            slots = tuple(Slot(add(j, path + (j,)), j) for j in children)
            density = int(records[i, -1])
            key = 64 + i if children else density
            self.definitions[key] = Concept(
                key,
                slots,
                tuple((i, j, "contact") for j in children),
                {"density": density, "bounds": "per occurrence"},
                {"material": "renderer depth ramp", "rgb": [65, 123, 176]},
                {"source": "observed contacts", "roles": [s.role for s in slots]},
            )
            edge = next((l for l in links if l["child"] == i), None)
            self.occurrences[path] = Occurrence(
                path,
                key,
                i,
                tuple(records[i, :6].tolist()),
                tuple(edge["pivot"]) if edge else (0.0, 0.0, 0.0),
                float(edge["gap"]) if edge else 0.0,
            )
            return key

        self.root = add(root, ())
        self.predictions = []
        if freq is not None:
            a = arrangement(records)
            for i, r, role, y in contexts(a):
                parent = int(a[r, -1])
                hist = freq.rows.get((parent, *role), {})
                dist = freq.query(parent, role)
                self.predictions.append(
                    {
                        "address": i,
                        "context_anchor": r,
                        "geometry_role": role,
                        "parent_density": parent,
                        "support": sum(hist.values()),
                        "observed": y,
                        "distributions": {k: v.tolist() for k, v in dist.items()},
                    }
                )
        # Attach probabilistic alternatives only when the box anchor and
        # the observed contact edge agree. Otherwise retain the observation.
        for node_id, node in self.definitions.items():
            rules = dict(node.expansion_rules)
            rules["conditional"] = {
                s.role: j
                for s in node.children
                for j, row in enumerate(self.predictions)
                if row["address"] == s.role and row["context_anchor"] == node_id - 64
            }
            self.definitions[node_id] = replace(node, expansion_rules=rules)
        assert self.code() == code

    def fill(self, path, method="geometry"):
        """Predict a missing type with supplied bounds and the other densities fixed."""
        if method not in ("global", "geometry", "parent"):
            raise ValueError("unknown conditioning")
        path = tuple(path)
        if not path or path not in self.occurrences:
            raise KeyError(path)
        node = self.definitions[self.occurrences[path[:-1]].type]
        row = self.predictions[node.expansion_rules["conditional"][path[-1]]]
        dist = np.asarray(row["distributions"][method])
        values, _ = unpack(self.code())
        values[row["address"], -1] = np.argmax(dist)
        return pack(values, self.mode)

    def code(self):
        records = np.empty((5, 7), int)
        for path, node in expand(self.definitions, self.root):
            occurrence = self.occurrences[path]
            records[occurrence.address] = [
                *occurrence.bounds,
                node.variations["density"],
            ]
        return pack(records, self.mode)

    def edit(self, *, path=None, type_id=None, degrees=(0, 0, -32)):
        if (path is None) == (type_id is None):
            raise ValueError("choose one path or one type")
        nodes = expand(self.definitions, self.root)
        hits = [
            p
            for p, c in nodes
            if (path is not None and p == tuple(path)) or c.id == type_id
        ]
        if not hits:
            raise KeyError("unknown path or type")
        xyz, ids = decode(self.model, self.code())
        result = xyz.copy()
        # Execute the saved tree and its pivots. Never re-fit contacts during edits.
        matrix = Rotation.from_euler("xyz", degrees, degrees=True).as_matrix().T
        rotation = unpack_rotation(pack_rotation(matrix))
        mask = np.zeros(len(xyz), bool)
        for p in hits:
            pivot = np.asarray(self.occurrences[p].pivot)
            addresses = [
                self.occurrences[q].address for q, _ in nodes if q[: len(p)] == p
            ]
            sel = np.isin(ids, addresses)
            result[sel] = (xyz[sel] - pivot) @ rotation + pivot
            mask |= sel
        if (np.abs(result) > 1).any():
            raise ValueError("the rotated piece would leave the canonical cube")
        np.testing.assert_array_equal(result[~mask], xyz[~mask])
        return result, mask

    def describe(self):
        return {
            "root": self.root,
            "definitions": [asdict(d) for d in self.definitions.values()],
            "occurrences": [
                asdict(self.occurrences[p])
                for p, _ in expand(self.definitions, self.root)
            ],
            "relations": self.links,
            "role_predictions": self.predictions,
            "mode": self.mode,
        }


def main():
    with np.load(FILE) as w:
        model = Local(w)
    freq = Frequencies(model.index)
    program = json.loads(Path("run/assembly_supports.json").read_text())["program"]
    graph = Graph(model, bytes.fromhex(program["after"]), freq)
    for name, selection in (("role", {"path": (0,)}), ("shared", {"type_id": 16})):
        xyz, mask = graph.edit(**selection)
        print(name, int(mask.sum()), len(xyz) - int(mask.sum()))
    results = []
    for case in json.loads(Path("run/assembly_range.json").read_text())["cases"]:
        code = bytes.fromhex(case["codes"]["exact"])
        g = Graph(model, code)
        a = arrangement(unpack(code)[0])
        scores = []
        for i, r, role, child in contexts(a):
            dist = freq.query(int(a[r, -1]), role)
            scores.append(
                {
                    k: [float(-np.log2(p[child])), int(p.argmax() == child)]
                    for k, p in dist.items()
                }
            )
        results.append(
            {"id": case["id"], "definitions": len(g.definitions), "scores": scores}
        )
    report = {}
    for name in ("global", "geometry", "parent"):
        vals = np.array([[item[name] for item in c["scores"]] for c in results]).mean(1)
        report[name] = vals
        print(name, vals.mean(0))
    scores = {}
    for a, b in (("global", "geometry"), ("geometry", "parent")):
        delta = report[a][:, 0] - report[b][:, 0]
        boot = np.random.default_rng(117).choice(delta, (10000, len(delta))).mean(1)
        scores[b] = {
            "bits_saved": float(delta.mean()),
            "ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        }
    print(scores)
    result = {
        "table": graph.describe(),
        "mask_test": {
            "cases": results,
            "means": {k: v.mean(0).tolist() for k, v in report.items()},
            "delta": scores,
        },
    }
    Path("run/slot_graph.json").write_text(
        json.dumps(result, allow_nan=False, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()
