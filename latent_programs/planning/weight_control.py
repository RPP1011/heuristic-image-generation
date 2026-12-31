"""Supervised diagnostic. Compile pooled shape weights to a prior over grid splits."""

import json

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.fft import idctn
from scipy.special import expit

from continuum.grid import reduce
from fullscene.shapes import sample
from motion.anchor_replay import GREEN, PAPER, text
from planning.data import ROOT, split_ids
from planning.model import Planner, detail
from program import tokens

OUT = ROOT / "control"


def weights(prompt):
    with np.load("run/fullscene.npz") as f:
        names = [w for w in tokens(prompt) if w + "/fields" in f]
        if len(names) != 1:
            raise ValueError("use a single known subject")
        name = names[0]
        return name, {k.split("/")[1]: f[k] for k in f if k.startswith(name + "/")}


def select(w, seed, width):
    """Prefer complex contours among bounded samples from the same distribution."""
    options = []
    for j in range(width):
        mask, meta = sample(w, seed + j * 256)
        soft = ndi.gaussian_filter(np.pad(mask.astype(float), 6), 1.8)
        dy, dx = np.gradient(soft)
        score = float(np.hypot(dx, dy).sum() / np.sqrt(soft.sum()))
        options.append((score, mask, meta))
    _, mask, meta = max(options, key=lambda row: row[0])
    meta["candidate_scores"] = [float(x[0]) for x in options]
    return mask, meta


def guide(w, seed, layout, amount, width):
    # The silhouette is sampled from pooled weights, never an input mask.
    mask, meta = select(w, seed, width)
    k = meta["family"]
    rng = np.random.default_rng(seed)
    n = 64
    a, b = mask.shape
    pts = (
        (np.indices((n, n)) + 0.5 - n / 2) * (max(a, b) / (0.79 * n))
        + np.array([a, b])[:, None, None] / 2
        - 0.5
    )
    shape = ndi.map_coordinates(mask.astype(float), pts, order=1, mode="constant")
    distance = ndi.distance_transform_edt(shape > 0.5) - ndi.distance_transform_edt(
        shape <= 0.5
    )
    q = expit(2 * distance)
    # Color and texture statistics are family aggregates. A single random
    # brightness field modulates the entire grid. No rendered regions.
    coords = (pts + 0.5) * 16 / np.array([a, b])[:, None, None] - 0.5
    if meta["flip"]:
        coords[1] = 15 - coords[1]
    rgb = w["color"][k].astype(float) / 8
    color = np.stack(
        [
            ndi.map_coordinates(v, coords, order=1, mode="nearest")
            for v in rgb.transpose(2, 0, 1)
        ],
        axis=2,
    )
    power = np.expm1(w["power"][k].astype(float) / 32)
    correlated = idctn(power * rng.normal(size=power.shape), norm="ortho")
    texture = ndi.map_coordinates(correlated, coords, order=1, mode="reflect")
    base = ndi.zoom(layout, (8, 8, 1), order=1)
    mean = rgb.mean((0, 1))
    # A contrastive change to the planner's color prior, with the same
    # equations for every word. Keep independent control over its strength.
    polarity = 1 if base.mean() < mean.mean() else -1
    chroma = mean - mean.mean()
    lift = 8 * polarity + 1.7 * chroma
    grad = np.gradient(ndi.gaussian_filter(q, 1.2))
    delta = (
        q[..., None] * (lift + 0.7 * (color - mean) + 0.7 * texture[..., None])
        + (grad[0] + grad[1])[..., None] * 14
    )
    field = ndi.gaussian_filter(rng.normal(size=(n, n)), 1.5)
    prior = 15.5 + 0.63 * (base - 15.5) + 5 * field[..., None]
    vals = prior + amount * delta
    meta.update(polarity=polarity, guide=amount, color_shift=lift.tolist())
    return vals.clip(0, 31), meta


def compile_grid(m, prompt, seed, amount=1.0, width=1):
    noun, w = weights(prompt)
    prob, _ = m.prior.distribution(prompt)
    # Average several plausible root layouts to limit high-contrast clutter.
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(prob), 5, p=prob)
    coarse = m.prior.layouts[ids].astype(float) * (31 / 255)
    layout = coarse.mean(0) * 0.55 + coarse[0] * 0.45
    field, meta = guide(w, seed, layout, amount, width)
    target = {64: field[None]}
    for n in [32, 16, 8]:
        target[n] = reduce(target[n * 2])
    base = np.rint(target[8][0]).astype("u1")
    program = {
        "subject": noun,
        "text": prompt,
        "seed": seed,
        "layouts": ids.tolist(),
        "prior": meta,
        "rgb5": base.tolist(),
        "splits": {},
    }
    x = base.astype(float)
    for n in (8, 16, 32):
        # Reuse the finer 128-way dictionary at the extra 32-to-64 step.
        centers = m.trees[min(n, 16)]["centers"]
        idx = split_ids(target[n * 2], target[n], centers)[0]
        program["splits"][str(n)] = idx.tolist()
        x = expand(x, idx, centers)
    # Reuse the frozen detail table, dependent on the new colors.
    atoms = detail(m.prior.fine, np.rint(x).astype("u1"), rng.random((64, 64)))
    program["atoms"] = atoms.tolist()
    return program


def expand(x, idx, centers):
    n = len(x)
    delta = centers[idx].reshape(n, n, 2, 2, 3)
    return (
        (x[:, :, None, None, :] + delta)
        .clip(0, 31)
        .transpose(0, 2, 1, 3, 4)
        .reshape(2 * n, 2 * n, 3)
    )


def replay(m, p):
    x = np.asarray(p["rgb5"], float)
    for n in (8, 16, 32):
        x = expand(x, np.asarray(p["splits"][str(n)]), m.trees[min(n, 16)]["centers"])
    a = np.asarray(p["atoms"])
    return m.decode(np.dstack([np.rint(x), a % 256, a // 256]).astype("u1"))


def main(width=1):
    directory = OUT if width == 1 else OUT / "search"
    directory.mkdir(parents=True, exist_ok=True)
    model = Planner()
    board = Image.new("RGB", (1000, 1135), PAPER)
    pen = ImageDraw.Draw(board)
    text(
        pen,
        24,
        20,
        "What can pooled shape weights add?"
        if width == 1
        else f"Contour search across {width} candidates per seed",
        30,
        True,
    )
    text(
        pen,
        24,
        71,
        "Supervised control  /  Fixed class vocabulary  /  First four seeds  /  One grid per image",
        18,
    )
    for i, name in enumerate(["giraffe", "horse", "airplane", "bicycle"]):
        for seed in range(4):
            p = compile_grid(
                model, ("an " if name == "airplane" else "a ") + name, seed, width=width
            )
            image = replay(model, p)
            stem = directory / f"{name}_{seed}"
            stem.with_suffix(".json").write_text(
                json.dumps(p, separators=(",", ":")) + "\n"
            )
            image.save(stem.with_suffix(".png"))
            x, y = 24 + 240 * seed, 112 + 254 * i
            board.paste(image.resize((224, 224), Image.Resampling.LANCZOS), (x, y))
            text(
                pen,
                x,
                y + 230,
                f"{name}   /   family {p['prior']['family']}",
                16,
                True,
                GREEN,
            )
    board.save(directory / "sheet.png")


if __name__ == "__main__":
    main()
    main(12)
