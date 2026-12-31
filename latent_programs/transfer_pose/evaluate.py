"""Independent assessment of decoded poses, surface identity and localized edits."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from motion.front import draw
from passive.evaluate import clicks
from passive.visibility import margin, metrics, truth
from tree.evaluate import average, iou, mark, point_target, project
from tree.fit import ROOT as TREE

from .read import DEV, HELD, ROOT
from .transport import assemble, forecast, tracks


def distance(a, b):
    return np.linalg.norm(a - b, axis=-1) * 1000


def reference(name, m, idx):
    with np.load(ROOT / f"{name}_eval.npz") as data:
        s = {
            k: data[k]
            for k in (
                "actions",
                "cameras",
                "images",
                "query",
                "query_z",
                "transforms",
                "rest_to_frame",
            )
        }
        s["links"] = data["links"][-1][tuple(idx)]
    with np.load(TREE / f"{name}_eval.npz") as data:
        s["original_links"] = data["links"][tuple(m["indices"])]
    return s


def transport_errors(name, s, x, methods, raw):
    n = len(raw[0])
    links = s["links"][:n]
    changed = np.abs(s["transforms"] - np.eye(4)).max(axis=(0, 2, 3)) > 1e-4
    moving = changed[links]
    stats = {}
    for t in [9, 6, 0]:
        y = point_target(x[:n], links, s["transforms"][t])
        positions = {method: b.pose(b.q[t])[:n] for method, b in methods.items()}
        positions.update(flow=raw[10 - t], hold=x[:n])
        stats[str(10 - t)] = {
            method: average(distance(z, y)[moving]) for method, z in positions.items()
        }
    q = s["actions"][:11]
    coarse = json.loads(Path("run/pose_fresh.json").read_text())[name]["tree"]["coarse"]
    readings = {k: b.q for k, b in methods.items()}
    readings.update(coarse=np.array(coarse) / 255.0, midpoint=np.full_like(q, 0.5))
    err = {key: float(np.abs(v - q).mean()) for key, v in readings.items()}
    return stats, err


def selectors(m, x, methods, s, test):
    links = s["links"]
    qs = clicks(x, links, s["transforms"], test)
    old = clicks(
        m["points"][:, :3],
        s["original_links"],
        s["transforms"],
        np.ones(len(m["points"]), bool),
    )
    masks = []
    for sample, ids in qs:
        # A separate seed in the original, isolated-movement calibration.
        pre = next((i for i, a in old if np.array_equal(a, ids)), None)
        flags = {}
        for key, b in methods.items():
            flags[key] = b.labels == b.labels[sample]
            if pre is not None:
                flags[key + "_prior"] = b.labels == b.ref_labels[pre]
        nearest = np.argsort(distance(x, x[sample]), kind="stable")
        nearby = np.zeros(len(x), bool)
        nearby[nearest[: int(flags["tree"].sum())]] = True
        flags["spatial"] = nearby
        masks.append((sample, pre, ids, flags))
    return masks


def geometry(m, x, methods, raw):
    n = len(raw[0])
    ids = np.r_[np.arange(n), cKDTree(raw[0]).query(x[n:])[1]]
    out = []
    for h in [1, 2]:
        frames = {k: b.future(h) for k, b in methods.items()}
        frames.update(
            hold=x,
            velocity=methods["tree"].future(h, 0),
            flow=x + (forecast(raw[::-1], h, 0) - raw[0])[ids],
            flow_acc=x + (forecast(raw[::-1], h) - raw[0])[ids],
        )
        out.append(frames)
    return out


def evaluate(name, include_color=False):
    m, x, idx, enc, f, methods = assemble(name, include_color)
    raw = tracks(name)
    np.testing.assert_array_equal(raw[0], x[: len(raw[0])])
    frames = geometry(m, x, methods, raw)
    s = reference(name, m, idx)
    test = np.arange(len(x)) >= len(raw[0])
    history, mae = transport_errors(name, s, x, methods, raw)
    masks = selectors(m, x, methods, s, test)
    links = s["links"]
    cams = [project(p, f) for p in s["cameras"]]
    query = [
        {
            "sample": sample,
            "calibration_sample": pre,
            "links": np.flatnonzero(ids).tolist(),
            "group_iou": {k: iou(v[test], ids[links[test]]) for k, v in flags.items()},
        }
        for sample, pre, ids, flags in masks
    ]
    group = {k: average([r["group_iou"].get(k) for r in query]) for k in masks[0][3]}
    edits = {k: [] for k in group}
    new = []
    out = {}
    for key in frames[0]:
        stats = {"moving": [], "all": [], "rgb": [], "silhouette": []}
        occult = []
        for h in (1, 2):
            pos = frames[h - 1][key]
            target = point_target(x, links, s["transforms"][10 + h])
            diff = distance(pos, target)
            moving = (distance(x, target) >= 10) & test
            stats["moving"].extend(diff[moving])
            stats["all"].extend(diff[test])
            for i in range(3):
                j = 3 * h + i
                cam = cams[j]
                label = s["query"][j]
                fg = label >= 0
                rgb, support = draw(pos, enc, cam)
                stats["rgb"].append(
                    np.abs(rgb[fg].astype(float) - s["images"][j][fg]).mean()
                )
                stats["silhouette"].append(iou(support, fg))
                seen, _ = truth(x, links, cams[i], s["query_z"][i], s["query"][i])
                visible, hidden = truth(target, links, cam, s["query_z"][j], label)
                valid = seen & test & (visible | hidden)
                if key == "tree":
                    new.append(hidden[valid])
                occult.append((hidden[valid], margin(pos, cam)[valid]))
                if key in methods:
                    for _, _, ids, flags in masks:
                        actual = fg & ids[label.clip(min=0)]
                        for method in (
                            key,
                            key + "_prior",
                            "spatial" if key == "tree" else None,
                        ):
                            if method not in flags:
                                continue
                            color, _ = draw(pos, mark(enc, flags[method]), cam)
                            change = (
                                np.abs(color.astype(int) - rgb).max(2) >= 32
                            ) & support
                            edits[method].append(iou(change, actual))
        out[key] = {k: average(v) for k, v in stats.items()}
        occlusion = metrics(*[np.concatenate(col) for col in zip(*occult, strict=True)])
        out[key].update(occlusion)
    row = {
        "name": name,
        "control_mae": mae,
        "history_mm": history,
        "forecast": out,
        "queries": query,
        "group": group,
        "edits": {k: average(v) for k, v in edits.items()},
        "occlusions": int(np.concatenate(new).sum()),
        "visibility_tests": sum(map(len, new)),
    }
    print(name, mae, history["10"], out["tree"], row["edits"], flush=True)
    return row


def summary(rows):
    index = np.random.default_rng(251).integers(len(rows), size=(10000, len(rows)))

    def table(values, sign):
        res = {}
        for k in values[0]:
            a = np.array([v[k] for v in values])
            gain = sign * (np.array([v["tree"] for v in values]) - a)
            res[k] = {
                "mean": float(a.mean()),
                "tree_wins": int((gain > 0).sum()),
                "gain": float(gain.mean()),
                "interval": np.quantile(gain[index].mean(1), [0.025, 0.975]).tolist(),
            }
        return res

    scores = {
        k: table([r[k] for r in rows], 1 if k != "control_mae" else -1)
        for k in ("control_mae", "group", "edits")
    }
    for lag in ("1", "4", "10"):
        scores["lag" + lag] = table([r["history_mm"][lag] for r in rows], -1)
    for stat in ["moving", "all", "rgb", "silhouette", "auc", "f1"]:
        scores[stat] = table(
            [{k: v[stat] for k, v in r["forecast"].items()} for r in rows],
            1 if stat in ("silhouette", "auc", "f1") else -1,
        )
    return scores


if __name__ == "__main__":
    import sys

    color = "--color" in sys.argv
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(evaluate, DEV + HELD, [color] * len(DEV + HELD)))
    held = summary(rows[len(DEV) :])
    Path("run/pose_results.json").write_text(
        json.dumps({"held": held, "robots": rows}, indent=2, allow_nan=False) + "\n"
    )
