"""Train inspectable trees directly from polygons. No predicted labels as inputs."""

import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from .fetch import CACHE, OFFSETS, SYNSETS

GEOM = ["relative_width", "relative_height", "fill", "center_x", "center_y"]
TEXTURE = ["x", "y", "edge_x", "edge_y", "coarse_x", "coarse_y", "variation"]
# Strip only the category namespace, preserving compound part names.
PREFIX = [
    "rocking chair",
    "folding chair",
    "dining table",
    "table lamp",
    "television",
    "wall clock",
    "zebra",
    "tiger",
    "ballplayer",
    "langur",
    "sports car",
    "school bus",
    "minibus",
    "bicycle-built-for-two",
    "tow truck",
    "warplane",
    "speedboat",
    "tiger shark",
]


def load(key):
    return json.loads(gzip.decompress((CACHE / f"{key}.json.gz").read_bytes()))


def geometry(mask, parent):
    x, y, w, h = cv2.boundingRect(mask)
    a, b, u, v = parent
    if not w * h * u * v:
        raise ValueError("Empty mask")
    return [
        w / u,
        h / v,
        cv2.countNonZero(mask) / (w * h),
        (x + w / 2 - a) / u,
        (y + h / 2 - b) / v,
    ]


def pin(key, prefix):
    doc = load(key)
    roles = {c["id"]: c["name"].removeprefix(prefix + " ") for c in doc["categories"]}
    parts = defaultdict(list)
    for ann in doc["annotations"]:
        parts[ann["image_id"]].append(ann)
    for j, im in enumerate(
        sorted(doc["images"], key=lambda r: sha256(r["file_name"].encode()).digest())
    ):
        boxes = []
        for ann in parts[im["id"]]:
            m = np.zeros((im["height"], im["width"]), np.uint8)
            for poly in ann["segmentation"]:
                cv2.fillPoly(m, [np.rint(np.reshape(poly, (-1, 2))).astype("i4")], 1)
            if m.any():
                boxes.append((roles[ann["category_id"]], m))
        parent = cv2.boundingRect(np.maximum.reduce([m for _, m in boxes]))
        for role, m in boxes:
            yield j % 5 == 0, im["file_name"], role, geometry(m, parent)


def ade(rows, w, h):
    masks = {}
    for i, name, p, x, y in rows:
        m = np.zeros((h, w), np.uint8)
        cv2.fillPoly(m, [np.column_stack([x, y]).astype("i4")], 1)
        masks[i] = m
    parents = {i: name for i, name, *_ in rows}
    for i, name, p, _, _ in rows:
        if p is not None and masks[i].any() and masks[p].any():
            yield parents[p], name, geometry(masks[i], cv2.boundingRect(masks[p]))


def features(gray):
    y, x = np.indices(gray.shape)
    a = gray.astype("f") / 255
    fields = [x / gray.shape[1], y / gray.shape[0]]
    for size in (5, 21):
        for axis in (1, 0):
            edge = np.abs(cv2.Sobel(a, cv2.CV_32F, axis, 1 - axis))
            fields.append(cv2.blur(edge, (size, size)))
    fields.append(cv2.blur(a * a, (15, 15)) - cv2.blur(a, (15, 15)) ** 2)
    return np.stack(fields, axis=-1).astype("f")


def pixels(gray, rows, w, h):
    # Independent masks allow overlap. Read the image without any annotation features.
    x = features(gray)[2::5, 2::5].reshape(-1, len(TEXTURE))
    ys, xs = np.indices(gray.shape)
    yy = ((ys[2::5, 2::5] + 0.5) * h / len(gray)).astype(int)
    xx = ((xs[2::5, 2::5] + 0.5) * w / gray.shape[1]).astype(int)
    labels = defaultdict(lambda: np.zeros(len(x), bool))
    for _, name, p, u, v in rows:
        if p is None:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.column_stack([u, v]).astype("i4")], 1)
            labels[name] |= m[yy, xx].ravel().astype(bool)
    return x, dict(labels)


def tree(x, y, fields, minimum, balanced=False):
    model = DecisionTreeClassifier(
        class_weight="balanced" if balanced else None,
        max_depth=6,
        min_samples_leaf=minimum,
        random_state=42,
    )
    model.fit(np.asarray(x)[:, : len(fields)], y)
    t = model.tree_

    def visit(i):
        if t.children_left[i] < 0:
            return model.classes_[t.value[i, 0].argmax()].item()
        return [
            fields[t.feature[i]],
            float(t.threshold[i]),
            visit(t.children_left[i]),
            visit(t.children_right[i]),
        ]

    return visit(0)


def apply(rule, fields, x):
    x = np.asarray(x, dtype="f")

    def visit(r, idx):
        if not isinstance(r, list):
            for j in idx:
                out[j] = r
            return
        name, threshold, left, right = r
        low = x[idx, fields.index(name)].astype(float) <= threshold
        visit(left, idx[low])
        visit(right, idx[~low])

    out = [None] * len(x)
    visit(rule, np.arange(len(x)))
    return np.array(out)


def roles(train, test):
    y, x = zip(*train)
    actual, q = zip(*test)
    majority = Counter(y).most_common(1)[0][0]
    report = {
        "fit": len(y),
        "test": len(q),
        "labels": len(set(y)),
        "majority": actual.count(majority),
    }
    for key, fields in [("size_only", GEOM[:3]), ("spatial", GEOM)]:
        rule = tree(x, y, fields, 8)
        report[key] = int((apply(rule, fields, q) == actual).sum())
    return report, rule


def masks(train, test):
    rules = {}
    counts = Counter(k for _, labels in train for k in labels)
    report = {}
    x, q = [np.vstack([a for a, _ in group]) for group in (train, test)]
    for name, count in counts.most_common():
        if count < 6:
            continue
        y, target = [
            np.concatenate(
                [labels.get(name, np.zeros(len(a), bool)) for a, labels in group]
            )
            for group in (train, test)
        ]
        stats = {"training_images": count, "positive_samples": int(target.sum())}
        for mode, fields in [
            ("position", TEXTURE[:2]),
            ("edges", TEXTURE),
            ("balanced_position", TEXTURE[:2]),
            ("balanced_edges", TEXTURE),
        ]:
            rule = tree(x, y, fields, 90, balanced=mode.startswith("balanced"))
            pred = apply(rule, fields, q)
            union = int((pred | target).sum())
            stats[mode] = [int((pred & target).sum()), union]
        rules[name] = rule
        report[name] = stats
    valid = [r for r in report.values() if r["positive_samples"]]
    means = {
        k: float(np.mean([r[k][0] / r[k][1] for r in valid]))
        for k in ("position", "edges", "balanced_position", "balanced_edges")
    }
    return {"labels": report, "mean_iou": means}, rules


# Explicit parent aliases only. Never infer a parent from a child label.
FAMILIES = {
    "rocking chair": "chair",
    "folding chair": "chair",
    "dining table": "table",
    "table lamp": "lamp",
    "sports car": "car",
    "minibus": "bus",
    "school bus": "bus",
    "ballplayer": "person",
    "wall clock": "clock",
}


def conditional(train, test):
    groups = defaultdict(list)
    for parent, name, x in train:
        groups[parent].append((name, x))
    rules = {}
    for parent, examples in groups.items():
        y, x = zip(*examples)
        rules[parent] = tree(x, y, GEOM, 3)
    hits = known = prior = 0
    for parent, name, x in test:
        if parent in rules:
            known += 1
            prior += int(
                Counter(n for n, _ in groups[parent]).most_common(1)[0][0] == name
            )
            hits += int(apply(rules[parent], GEOM, [x])[0] == name)
    return {
        "test": len(test),
        "known_parent": known,
        "parent_majority": prior,
        "parent_spatial": hits,
    }, rules


def main():
    samples = [[], []]
    parts = [[], []]
    ids = [set(), set()]
    for key, prefix in zip(SYNSETS, PREFIX, strict=True):
        for held, uid, name, x in pin(key, prefix):
            ids[held].add(uid)
            parts[held].append((FAMILIES.get(prefix, prefix), name, x))
    report = {"pin_images": list(map(len, ids))}

    def plain(group):
        return [(n, x) for _, n, x in group]

    report["pin"], pin_rule = roles(*map(plain, parts))
    report["pin_conditional"], _ = conditional(*parts)
    ade_parts = [[], []]
    scenes = [[], []]
    for j, key in enumerate(OFFSETS):
        held = j % 5 == 4
        for uid, w, h, rows in load(key):
            ids[held].add(uid)
            scenes[held].append(uid)
            gray = cv2.imread(str(CACHE / (uid + ".png")), 0)
            samples[held].append(pixels(gray, rows, w, h))
            ade_parts[held].extend(ade(rows, w, h))
    if ids[0] & ids[1]:
        raise ValueError("Image split collision")
    report["ade_images"] = list(map(len, scenes))
    report["ade_parts"], _ = roles(*map(plain, ade_parts))
    report["pooled_on_ade"], pooled = roles(
        plain(parts[0] + ade_parts[0]), plain(ade_parts[1])
    )
    report["ade_conditional"], _ = conditional(*ade_parts)
    report["joint_conditional"], children = conditional(
        parts[0] + ade_parts[0], ade_parts[1]
    )
    report["ade_masks"], rules = masks(*samples)
    out = Path(__file__).parent
    for name, obj in [
        ("results", report),
        (
            "rules",
            {"children": children, "pin": pin_rule, "pooled": pooled, "masks": rules},
        ),
    ]:
        (out / (name + ".json")).write_text(
            json.dumps(obj, indent=2 if name == "results" else None, allow_nan=False)
            + "\n"
        )
    print(report["ade_masks"]["mean_iou"])
    print({k: v for k, v in report.items() if k != "ade_masks"})


if __name__ == "__main__":
    main()
