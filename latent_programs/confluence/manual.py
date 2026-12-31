"""Write coordinates explicitly, bypassing text, settings and pose selection."""

import argparse
from pathlib import Path

import numpy as np

from .field import infer
from .generate import save
from .joint import vocabulary


def written(word, index=0):
    data = vocabulary()[word]
    if not 0 <= index < len(data):
        raise ValueError("No such pose")
    state, ids, _ = data[index]
    valid = state[..., 7] >= 16
    xy = np.argwhere(valid)[:, ::-1] * 4 + 2
    xy -= (xy.min(0) + xy.max(0)) // 2
    w, h = np.ptp(xy, axis=0) + 4
    scale = int(min(21600 / w, 9400 / h, 260))
    samples = state[valid]
    lum = samples[:, 1:4] @ [0.25, 0.60, 0.15]
    ramp = (lum - np.median(lum))[:, None]
    nodes = []
    for y, tone in [(69, [221, 40, 34]), (187, [24, 85, 220])]:
        shade = np.clip(1 + ramp / 18, 0.18, 1.14)
        light = np.clip((ramp - 4) / 18, 0, 0.54)
        color = np.rint(
            (np.array(tone) * shade * (1 - light) + 255 * light) * 31 / 255
        ).clip(0, 31)
        points = np.column_stack(
            [xy, ids[valid], samples[:, 0], color, samples[:, 4:7]]
        ).astype(int)
        nodes.append(
            {
                "x": 128,
                "y": y,
                "width": scale,
                "height": scale,
                "angle": 0,
                "points": points.tolist(),
            }
        )
    ambient = np.zeros((16, 16, 3))
    ambient[:] = [16, 23, 29] + (np.arange(16)[:, None, None] / 15) * [12, 6, 1]
    return {"ambient": np.rint(ambient * 256).astype(int).tolist(), "nodes": nodes}


def hand_code():
    # Pure codebook coordinates. No observation, prompt or image encoder.
    grid = np.zeros((64, 64, 5), int)
    grid[:] = [18, 23, 22, 11, 2]
    grid[18:46, 19:45] = [8, 10, 9, 80, 9]
    grid[24:40, 25:39] = [28, 18, 7, 117, 6]
    return {"tokens": grid.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("word", nargs="?")
    parser.add_argument("--pose", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("written"))
    args = parser.parse_args()
    if args.word:
        p = written(args.word, args.pose)
        save(args.out, infer(p), p)
    else:
        save(args.out, hand_code())


if __name__ == "__main__":
    main()
