"""Induce a role graph and quantized rest shapes from structural latent records."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from tabby.program import visibility

from .features import N, features, train_forest
from .shapes import expanded
from .sources import CACHE, ROSTER, RUN, load_skill


def descendants(groups, key):
    items = {key}
    while True:
        expanded = items | {k for k, g in groups.items() if g.get("parent") in items}
        if items == expanded:
            return items
        items = expanded


def box(scene, key):
    names = descendants(scene["groups"], key)
    paths = [
        np.asarray(s["outline"]).reshape(-1, 2)
        for s in scene["surfaces"].values()
        if s["parent"] in names
    ]
    vertices = np.concatenate(paths)
    return np.r_[vertices.min(0), vertices.max(0)]


def proper_parts(scene, key):
    parts = descendants(scene["groups"], key)
    return {k: v for k, v in scene["groups"].items() if k in parts}


def resample(xy, count):
    xy = np.vstack([xy, xy[0]])
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    t = np.linspace(0, length[-1], count, endpoint=False)
    return np.stack([np.interp(t, length, v) for v in xy.T], 1)


def pooled(paths):
    # Preserve shared corner correspondences where supplied, otherwise match
    # cyclic start and winding by minimum squared distance in local coordinates.
    n = int(np.clip(round(np.median(list(map(len, paths)))), 4, 28))
    samples = [a if len(a) == n else resample(a, n) for a in paths]
    ref = samples[0]
    aligned = []
    for a in samples:
        options = np.stack(
            [np.roll(w, i, axis=0) for w in (a, a[::-1]) for i in range(n)]
        )
        aligned.append(options[((options - ref) ** 2).sum((1, 2)).argmin()])
    return np.round(np.mean(aligned, axis=0), 4).tolist()


def learn_graph(examples, subject):
    parents = defaultdict(Counter)
    points = defaultdict(list)
    shapes = defaultdict(list)
    orders = defaultdict(list)
    boxes = []
    poses = []
    attributes = defaultdict(list)
    for e in examples:
        scene = e["scene"]
        group = proper_parts(scene, subject)
        rect = box(scene, subject)
        size = rect[2:] - rect[:2]
        center = rect[:2] + size / 2
        frame = np.array(e["bounds"])
        boxes.append(
            np.r_[
                (center - frame[:2]) / (frame[2:] - frame[:2]),
                size / (frame[2:] - frame[:2]),
            ]
        )
        anchors = {k: (np.array(v["pivot"]) - center) / size for k, v in group.items()}

        def cost(sign, anchors=anchors):
            return sum(
                np.square(a * [sign, 1] - poses[0][k]).sum()
                for k, a in anchors.items()
                if k in poses[0]
            )

        direction = -1 if poses and cost(-1) < cost(1) else 1
        poses.append({k: a * [direction, 1] for k, a in anchors.items()})
        for k, v in group.items():
            parent = "setting" if k == subject else v["parent"]
            parents[k][parent] += 1
            points[k].append(poses[-1][k])
        parts = [(k, v) for k, v in scene["surfaces"].items() if v["parent"] in group]
        for i, (k, o) in enumerate(parts):
            role = o["parent"], k
            xy = np.asarray(o["outline"]).reshape(-1, 2)
            shapes[role].append((xy - center) / size * [direction, 1])
            orders[role].append(i / len(parts))
            attributes[role].append(
                [
                    int(o.get("smooth", False)),
                    int(o.get("rounded", False)),
                    o.get("grain", [0])[0],
                ]
            )
    threshold = len(examples) / 2
    groups = {}
    for k, v in parents.items():
        if sum(v.values()) >= threshold:
            groups[k] = {
                "parent": v.most_common(1)[0][0],
                "pivot": np.mean(points[k], axis=0).round(4).tolist(),
                "votes": dict(v),
            }
    surfaces = []
    for (parent, name), paths in shapes.items():
        if len(paths) < threshold or parent not in groups:
            continue
        order = float(np.mean(orders[parent, name]))
        smooth, curve, grain = np.median(attributes[parent, name], axis=0)
        surfaces.append(
            {
                "parent": parent,
                "name": name,
                "outline": pooled(paths),
                "support": len(paths),
                "order": round(order, 4),
                "smooth": bool(smooth > 0.5),
                "rounded": bool(curve > 0.5),
                "grain": round(float(grain), 2),
            }
        )
    surfaces.sort(key=lambda v: v["order"])
    # Some parents are pure joints. Omit optional leaf nodes with no geometry.
    needed = {v["parent"] for v in surfaces}
    for k in list(needed):
        while k != subject:
            k = groups[k]["parent"]
            needed.add(k)
    groups = {k: v for k, v in groups.items() if k in needed}
    return {
        "subject": subject,
        "examples": len(examples),
        "groups": groups,
        "surfaces": surfaces,
        "mean_box": np.mean(boxes, 0).round(4).tolist(),
        "spread": np.std(boxes, 0).round(4).tolist(),
    }


def observation(subject, uid):
    skill = load_skill()
    scene = skill.read(RUN / "teachers" / str(uid) / "scene.json")
    ref, bounds = skill.reference(CACHE / f"{uid}.jpg")
    whole, local, inside = features(ref, bounds)
    return {
        "subject": subject,
        "uid": uid,
        "scene": scene,
        "bounds": bounds,
        "whole": whole,
        "local": local,
        "inside": inside,
    }


def train(records):
    names = sorted({r["subject"] for r in records})
    labels = np.array([names.index(r["subject"]) for r in records])
    w = {
        "subject": train_forest(
            np.stack([e["whole"] for e in records]), labels, None, 256, 10
        )
    }
    graphs = {}
    for name in names:
        examples = [r for r in records if r["subject"] == name]
        graph = learn_graph(examples, name)
        graphs[name] = graph
        # Supervise a patch classifier with the actual ownership of teacher
        # surfaces. Keep background as label zero. Drop coordinates from input.
        roles = ["background", *sorted(graph["groups"])]
        graph["roles"] = roles
        x, y, weight = [], [], []
        for e in examples:
            scene = e["scene"]

            def label(v, roles=roles, scene=scene):
                k = v["parent"]
                while k and k not in roles:
                    k = scene["groups"][k].get("parent")
                return roles.index(k) if k else 0

            lookup = np.array([0] + [label(v) for v in scene["surfaces"].values()])
            ids = visibility(scene, size=N // 2)
            ys = lookup[ids[e["inside"]]]
            x.append(e["local"][e["inside"]])
            y.append(ys)
            # Equal mass per frame, equal mass foreground/background.
            count = np.bincount((ys > 0).astype(int), minlength=2)
            weight.append(1 / np.maximum(1, count[(ys > 0).astype(int)]))
        w[name] = train_forest(
            np.concatenate(x), np.concatenate(y), np.concatenate(weight), 32, 42
        )
    return {"names": names, "graphs": graphs}, w


def save(folder, model, weights):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "layout.json").write_text(json.dumps(model, separators=(",", ":")) + "\n")
    np.savez_compressed(folder / "weights.npz", **weights)


def load(folder):
    folder = Path(folder)
    return expanded(json.loads((folder / "layout.json").read_text())), dict(
        np.load(folder / "weights.npz", allow_pickle=False)
    )


if __name__ == "__main__":
    save(
        RUN / "model",
        *train([observation(name, k) for name, ids in ROSTER.items() for k in ids]),
    )
