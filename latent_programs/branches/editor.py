"""Editable photo state. Preserve the original grouping and apply deltas before clipping."""

import hashlib

import numpy as np

import codec
from branches.affinity import PATH
from branches.coordinates import Coordinates
from branches.tree import at_area, group, index


def extra_slot(rgb, grid, book):
    """Match one more reusable brightness pattern against the first residual."""
    target = codec.detail(rgb[None])[0]
    first = book[grid[..., 3]] * codec.GAIN[grid[..., 4, None]]
    scores = (target - first) @ book.T / 16
    ids = scores.argmax(-1)
    gains = np.digitize(scores.max(-1), (codec.GAIN[:-1] + codec.GAIN[1:]) / 2)
    extra = np.stack([ids, gains], axis=-1).astype(np.uint8)

    def loss(code):
        delta = render(grid, book, code).astype(float) - rgb
        return (delta**2).reshape(grid.shape[0], 4, grid.shape[1], 4, 3).sum((1, 3, 4))

    extra[loss(extra) > loss(None)] = 0
    extra[extra[..., 1] == 0, 0] = 0
    return extra


def render(grid, book, extra=None):
    if extra is None:
        return np.rint(codec.render(grid[None], book)[0]).astype(np.uint8)
    detail = book[grid[..., 3]] * codec.GAIN[grid[..., 4, None]]
    detail += book[extra[..., 0]] * codec.GAIN[extra[..., 1, None]]
    rgb = codec.rgb(grid[..., :3]).repeat(4, 0).repeat(4, 1)
    return np.rint(
        np.clip(rgb + codec.unpack(detail[None])[0, ..., None], 0, 255)
    ).astype(np.uint8)


def source_id(grid, children, book, extra=None):
    """Bind a copied node address to its dictionary, starting grid and merge order."""
    digest = hashlib.sha256()
    for values in [
        np.asarray(grid.shape, dtype="<i8"),
        grid,
        np.asarray(children, dtype="<i8"),
        book,
        extra,
    ]:
        if values is not None:
            digest.update(values.tobytes())
    return digest.hexdigest()[:24]


class Edit:
    def __init__(self, grid, children, book, extra=None, operations=()):
        self.base = Coordinates(grid, children)
        self.source = source_id(grid, children, book, extra)
        self.book = book
        self.extra = extra
        self.operations = list(operations)
        self.parents, self.area = index(self.base.children)

    @classmethod
    def encode(cls, rgb, second=False, mode="color"):
        if (
            rgb.ndim != 3
            or rgb.shape[-1] != 3
            or rgb.dtype != np.uint8
            or any(x % 4 for x in rgb.shape[:2])
        ):
            raise ValueError("use uint8 RGB with both dimensions divisible by four")
        book = np.load("run/book.npy")
        grid = codec.encode(rgb[None], book)[0]
        with np.load(PATH) as params:
            children = group(grid, book, params, mode)
        return cls(
            grid, children, book, extra_slot(rgb, grid, book) if second else None
        )

    def at(self, x, y, cells=64):
        h, w = self.base.pattern.shape
        if not 0 <= x < 4 * w or not 0 <= y < 4 * h or cells < 1:
            raise ValueError("invalid point or area")
        return at_area(self.parents, self.area, (y // 4) * w + (x // 4), cells)

    def shift(self, node, delta):
        self.base.shift(node, delta)
        self.operations.append((int(node), *map(float, delta)))

    def apply(self, program):
        if program.get("source") != self.source:
            raise ValueError("edit refers to a different starting image or tree")
        nodes = program["nodes"]
        if not nodes:
            raise ValueError("empty selection")
        # Validate the whole operation before appending any of it.
        seen = set()
        for node in nodes:
            self.base.shift(node, program["delta"])
            pending = [node]
            while pending:
                i = pending.pop()
                if i in seen:
                    raise ValueError("overlapping regions")
                seen.add(i)
                if i >= self.base.pattern.size:
                    pending.extend(self.base.children[i - self.base.pattern.size])
        for node in nodes:
            self.shift(node, program["delta"])

    def undo(self):
        return self.operations.pop()

    def render(self):
        state = self.base
        for node, *delta in self.operations:
            state = state.shift(node, delta)
        return render(state.decode(), self.book, self.extra)

    def save(self, path):
        # A numeric node identifier is local to this topology. Never infer it from the preview.
        np.savez_compressed(
            path,
            grid=self.base.decode(),
            children=self.base.children,
            extra=self.extra if self.extra is not None else np.array([], np.uint8),
            book_hash=hashlib.sha256(self.book.tobytes()).hexdigest(),
            operations=np.asarray(self.operations, dtype=float).reshape(-1, 4),
        )

    @classmethod
    def load(cls, path):
        book = np.load("run/book.npy")
        with np.load(path, allow_pickle=False) as state:
            if state["book_hash"].item() != hashlib.sha256(book.tobytes()).hexdigest():
                raise ValueError("wrong pattern dictionary")
            extra = state["extra"]
            obj = cls(
                state["grid"], state["children"], book, extra if extra.size else None
            )
            for node, *delta in state["operations"]:
                obj.shift(int(node), delta)
            return obj
