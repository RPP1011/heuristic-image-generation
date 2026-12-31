"""Read and write the existing RGB5, pattern, gain grid through learned word evidence."""

import re
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from branches import tree
from branches.affinity import PATH
from program import Model


@lru_cache(maxsize=1)
def decoder():
    return Model()


def visual_codes(grid):
    y, x = np.indices((32, 32))
    c = grid[..., :3] // 8
    return {
        "place": y // 8 * 4 + x // 8,
        "color": c[..., 0] * 16 + c[..., 1] * 4 + c[..., 2],
        "detail": grid[..., 4] // 4,
    }


def evidence(model, text, grid):
    """No points, masks or other words supplied. Per-cell log evidence over the prior."""
    scores = {}
    terms = re.findall("[a-z]{2,}", text.lower())
    for f, code in visual_codes(grid).items():
        weight = np.zeros_like(model.priors[f])
        for term in terms:
            weight += np.log2(model.predict(f, term) / model.priors[f])
        scores[f] = weight[code]
    return scores


@dataclass(frozen=True)
class Program:
    seed: int
    cells: tuple
    rgb_delta: tuple
    gain_delta: int

    def __post_init__(self):
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("invalid seed")
        if (
            not self.cells
            or len(set(self.cells)) != len(self.cells)
            or not all(type(c) is int and 0 <= c < 1024 for c in self.cells)
        ):
            raise ValueError("invalid cell selection")
        if (
            len(self.rgb_delta) != 3
            or any(type(v) is not int or abs(v) > 31 for v in self.rgb_delta)
            or type(self.gain_delta) is not int
            or abs(self.gain_delta) > 15
        ):
            raise ValueError("invalid displacement")


@lru_cache(maxsize=16)
def base(seed):
    grid = decoder().generate("", seed)[0]
    grid.flags.writeable = False
    return grid


@lru_cache(maxsize=16)
def groups(seed):
    with np.load(PATH) as params:
        children = tree.group(base(seed), decoder().book, params)
    return children, *tree.index(children)


def single_term(text):
    if not re.fullmatch("[a-zA-Z]{2,}", text):
        raise ValueError("supply one alphabetic term of at least two letters")
    return text.lower()


def intervene(model, program, term):
    """Substitute one written meaning at a fixed address, with the seed frozen."""
    term = single_term(term)
    color = model.predict("color", term) - model.priors["color"]
    gain = model.predict("detail", term) - model.priors["detail"]
    centers = np.indices((4, 4, 4)).reshape(3, 64) * 8 + 3.5
    return replace(
        program,
        rgb_delta=tuple(np.rint(centers @ color).astype(int).tolist()),
        gain_delta=round(float(gain @ np.arange(4) * 4)),
    )


def generate(model, term, seed=23):
    term = single_term(term)
    grid = base(seed)
    heat = sum(evidence(model, term, grid).values())
    children, parents, area = groups(seed)
    node = tree.at_area(parents, area, int(heat.argmax()), 64)
    cells = tuple(np.flatnonzero(tree.select(children, [node])).tolist())
    return intervene(model, Program(seed, cells, (0, 0, 0), 0), term)


def replay(program):
    """The latent decoder needs neither a text model nor an observation cache."""
    z = base(program.seed).copy()
    cells = z.reshape(-1, 5)
    idx = list(program.cells)
    cells[idx, :3] = np.clip(cells[idx, :3].astype(int) + program.rgb_delta, 0, 31)
    cells[idx, 4] = np.clip(cells[idx, 4].astype(int) + program.gain_delta, 0, 15)
    return z, decoder().decode(z)
