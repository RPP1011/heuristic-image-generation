"""Full-frame RGB to editable structure. Does not import manual guides."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .features import N, features, predict
from .learn import load
from .sources import RUN, load_skill


def outline_samples(graph):
    """Sample the learned pose and a band just outside it in normalized coordinates."""
    n = 72
    canvas = np.zeros((n + 16, n + 16), np.uint8)
    for surface in graph["surfaces"]:
        points = np.rint(np.array(surface["outline"]) * n + n / 2 + 8).astype("i4")
        cv2.fillPoly(canvas, [points], graph["roles"].index(surface["parent"]))
    outside = (cv2.dilate(canvas, np.ones((9, 9), np.uint8)) > 0) & (canvas == 0)

    def subset(mask, nmax):
        y, x = np.nonzero(mask)
        select = np.linspace(0, len(y) - 1, min(len(y), nmax)).astype(int)
        return ((np.stack([x[select], y[select]], 1) - 8) / n - 0.5), canvas[
            y[select], x[select]
        ].astype(int)

    return *subset(canvas != 0, 270), subset(outside, 125)[0]


def place(graph, prob, bounds):
    """Joint translation, scale, aspect and reflection from local likelihoods."""
    mean = np.array(graph["mean_box"])
    spread = np.maximum(graph["spread"], [0.1, 0.1, 0.12, 0.12])
    lt = np.array(bounds[:2])
    wh = np.array(bounds[2:]) - lt
    pts, roles, ring = outline_samples(graph)

    def search(options):
        candidates = np.array(options)
        centers = candidates[:, :2]
        sizes = candidates[:, 2:4]
        signs = candidates[:, 4]
        penalty = (((candidates[:, :4] - mean) / spread) ** 2).mean(1)

        def sample(p):
            q = centers[:, None, :] + sizes[:, None, :] * p[None, :, :]
            q[:, :, 0] = (
                centers[:, 0, None]
                + (q[:, :, 0] - centers[:, 0, None]) * signs[:, None]
            )
            bad = np.any((q < 0) | (q >= 1), 2)
            indices = np.clip(((lt + wh * q) * N / 256).astype(int), 0, N - 1)
            return indices[:, :, 1], indices[:, :, 0], bad

        i, j, bad = sample(pts)
        fg = 1 - prob[i, j, 0]
        own = prob[i, j, roles[None, :]]
        r, c, off = sample(ring)
        bg = prob[r, c, 0]
        value = (np.where(bad, -1, 0.75 * fg + 0.25 * own)).mean(1) + 0.52 * np.where(
            off, 0.5, bg
        ).mean(1)
        scores = value - 0.045 * penalty
        idx = int(np.argmax(scores))
        return candidates[idx], float(scores[idx])

    candidates = []
    for ratio in [0.67, 0.87, 1, 1.22, 1.45]:
        for aspect in [0.78, 1, 1.26]:
            w, h = mean[2:] * [ratio * aspect, ratio / aspect]
            for dx in np.arange(-3, 4) * 0.065:
                for dy in np.arange(-3, 4) * 0.065:
                    for flip in (1, -1):
                        candidates.append([mean[0] + dx, mean[1] + dy, w, h, flip])
    best, score = search(candidates)
    for step in [0.035, 0.016]:
        variants = [
            best + np.array([x, y, u, v, 0]) * step
            for x in (-1, 0, 1)
            for y in (-1, 0, 1)
            for u in (-1, 0, 1)
            for v in (-1, 0, 1)
        ]
        best, score = search(variants)
    return best, score


def backdrop(ref, bounds):
    """Estimate one optional horizon from a full-width change in median color."""
    g = {
        "world": {"pivot": [128, 128]},
        "setting": {"parent": "world", "pivot": [128, 128]},
    }
    s = {}

    def rect(name, l, t, r, b):
        s[name] = {
            "parent": "setting",
            "depth": len(s) + 1,
            "outline": [l, t, r, t, r, b, l, b],
            "rounded": True,
        }

    x, y, r, b = bounds
    if x > 0 or y > 0:
        s["margin"] = {
            "parent": "world",
            "depth": 1,
            "outline": [-1, -1, 257, -1, 257, 257, -1, 257],
            "tilt": False,
            "tone": {"base": [241, 237, 222]},
        }
        rect("field", x, y, r, b)
    else:
        rect("field", -1, -1, 257, 257)
    scan = ref[int(2 * y) : int(2 * b), int(2 * x) : int(2 * r)].astype(float)
    if len(scan) > 48:
        profile = np.median(scan, 1)
        gap = np.linalg.norm(profile[14:] - profile[:-14], axis=1)
        cut = int(np.argmax(gap)) + 7
        if gap[cut - 7] > 60 and len(scan) * 0.14 < cut < len(scan) * 0.86:
            rect("lower", x, round(y + cut * 0.5, 2), r, b)
    return {"units": "px at 256 square", "groups": g, "surfaces": s}


def assemble(ref, bounds, graph, pose, evidence=None):
    lt = np.array(bounds[:2])
    wh = np.array(bounds[2:]) - lt
    center = lt + pose[:2] * wh
    size = wh * pose[2:4] * [pose[4], 1]
    scene = backdrop(ref, bounds)
    groups = scene["groups"]
    surfaces = scene["surfaces"]
    shifts = {"setting": np.zeros(2)}

    def adjust(key):
        if key not in shifts:
            info = graph["groups"][key]
            prior = adjust(info["parent"])
            offset = np.zeros(2)
            direct = [s for s in graph["surfaces"] if s["parent"] == key]
            if evidence is not None and direct and key != graph["subject"]:
                # Score independent small displacements at surface centers and
                # halfway toward outline knots. Children inherit the parent's edit.
                field = evidence[:, :, graph["roles"].index(key)]
                samples = []
                for surface in direct:
                    points = center + size * np.array(surface["outline"]) + prior
                    samples.extend(0.55 * points + 0.45 * points.mean(0))
                samples = np.stack(samples)
                radius = np.maximum(
                    1.5, np.minimum(abs(size) * 0.055, np.ptp(samples, axis=0) * 0.45)
                )
                offsets = np.mgrid[-2:3, -2:3].reshape(2, -1).T * 0.5
                indices = np.clip(
                    ((samples[None] + (offsets * radius)[:, None]) * N / 256).astype(
                        int
                    ),
                    0,
                    N - 1,
                )
                score = field[indices[:, :, 1], indices[:, :, 0]].mean(1) - 0.04 * (
                    offsets**2
                ).sum(1)
                offset = radius * offsets[score.argmax()]
            shifts[key] = prior + offset
        return shifts[key]

    for key, role in graph["groups"].items():
        pivot = center + size * role["pivot"] + adjust(key)
        groups[key] = {
            "parent": role["parent"],
            "pivot": pivot.round(2).tolist(),
            "shift": [0, 0],
            "turn_deg": 0,
        }
    for spec in graph["surfaces"]:
        key = spec["parent"]
        pts = center + size * np.array(spec["outline"]) + shifts[key]
        pts = np.clip(pts, lt, lt + wh)
        obj = {
            "parent": key,
            "depth": len(surfaces) + 1,
            "outline": pts.round(2).ravel().tolist(),
        }
        if spec["rounded"]:
            obj["rounded"] = True
        if spec["smooth"]:
            obj["smooth"] = True
        if spec["grain"]:
            obj["grain"] = [spec["grain"], 0.71, 7, 1.6, 79 + obj["depth"]]
        surfaces[spec["name"]] = obj
    return scene


def encode(model, weights, ref, bounds, forced=None, prior=False):
    summary, local, _ = features(ref, bounds)
    enhanced = model.get("recognizer") == "ridge"
    if enhanced:
        from .recognize import classify, describe

        scores = classify(weights, describe(ref, bounds)[0])
    else:
        scores = predict(weights["subject"], summary[None])[0]
    label = forced or model["names"][scores.argmax()]
    graph = model["graphs"][label]
    if prior:
        pose, score, prob = np.r_[graph["mean_box"], 1], None, None
    else:
        prob = predict(weights[label], local.reshape(N * N, -1)).reshape(N, N, -1)
        pose, score = place(graph, prob, bounds)
    align = {}
    if enhanced and not prior:
        from .landmarks import anchor

        pose = anchor(ref, bounds, graph, pose, align)
    info = {
        "subject": label,
        ("scores" if enhanced else "votes"): dict(
            zip(model["names"], scores.tolist(), strict=True)
        ),
        "relative_pose": pose.round(4).tolist(),
        "fit_score": score,
        "label_supplied": bool(forced),
    }
    scene = assemble(ref, bounds, graph, pose, prob)
    if enhanced and not prior:
        from .landmarks import refine

        info["geometry"] = {**align, **refine(scene, ref, bounds)}
    return scene, info


def finish(scene, ref, skill):
    # Fully occluded materials receive an explicit flat fallback for future edits.
    ids = skill.visibility(scene)
    visible = set(np.unique(ids))
    for i, s in enumerate(scene["surfaces"].values(), 1):
        if i not in visible:
            s.pop("rounded", None)
            s["tilt"] = False
            s["tone"] = {"base": [128, 128, 128]}
    return skill.fit_scene(scene, ref)


def export(folder, scene, info, ref, skill):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    info["hidden"] = finish(scene, ref, skill)
    (folder / "scene.json").write_text(skill.dump(scene))
    (folder / "decisions.json").write_text(json.dumps(info, indent=2) + "\n")
    scene = skill.read(folder / "scene.json")
    tokens = skill.compile_scene(scene)
    (folder / "tokens.json").write_text(
        json.dumps(tokens, separators=(",", ":")) + "\n"
    )
    Image.fromarray(skill.decode(tokens)).save(folder / "decoded.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("photo", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--model", type=Path, help="Explicit six-class legacy model")
    cli.add_argument("--legacy", action="store_true", help="Reproduce the six-class experiment")
    cli.add_argument("--evidence", action="store_true", help="Report grounded whole-frame labels in shared mode")
    args = cli.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        cli.error("Use a new output directory")
    # Standalone archives of the original experiment ship only semantic_fit.
    if not (args.legacy or args.model) and (Path(__file__).resolve().parents[1] / "shared_vocab").is_dir():
        from shared_vocab.cli import from_photo

        print(json.dumps(from_photo(args.photo, args.out, evidence=args.evidence), indent=2))
        raise SystemExit(0)
    if args.evidence:
        cli.error("--evidence requires the shared vocabulary")
    skill = load_skill()
    ref, bounds = skill.reference(args.photo)
    scene, info = encode(*load(args.model or RUN / "v2/model"), ref, bounds)
    export(args.out, scene, info, ref, skill)
    print(info)
