"""Source-conditioned, sparse RGB-code edits for ordinary photographs."""

import hashlib
from dataclasses import dataclass

import numpy as np
from PIL import Image

from codec import encode
from photoedit import saliency, shape
from photoedit.language import parse
from regions.material import recolor
from regions.model import RegionModel

MODES = ("global", "component", "silhouette", "saliency", "relative")


@dataclass
class Source:
    rgb: np.ndarray
    grid: np.ndarray
    digest: str


def prepare(photo, book):
    """Keep the source as a residual carrier, alongside a regular 4x4 grid."""
    if isinstance(photo, Image.Image):
        photo = photo.convert("RGB")
    rgb = np.asarray(photo)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError("expected nonempty RGB uint8")
    h, w = rgb.shape[:2]
    pad = np.pad(rgb, ((0, -h % 4), (0, -w % 4), (0, 0)), mode="edge")
    grid = encode(pad[None], book)[0]
    return Source(rgb.copy(), grid, hashlib.sha256(rgb.tobytes()).hexdigest())


def apply(source, strength, target):
    """Edit only quantized RGB channels and composite the decoded difference.

    The 4x4 pattern and gain cancel in the pre-clipping difference. The
    original photo carries any remaining high-frequency detail. Interpolate
    adjacent block shifts weighted by coverage, then gate at native resolution.
    """
    h, w = source.rgb.shape[:2]
    alpha = np.asarray(strength, np.float32)
    if alpha.shape != (h, w) or not ((alpha >= 0) & (alpha <= 1)).all():
        raise ValueError("expected one strength in [0,1] per pixel")
    rows, cols = source.grid.shape[:2]
    cover = (
        np.pad(alpha, ((0, -h % 4), (0, -w % 4))).reshape(rows, 4, cols, 4).mean((1, 3))
    )
    edited = recolor(source.grid, (cover > 0).astype(float), target)
    delta = (edited[..., :3].astype(np.float32) - source.grid[..., :3]) * (255 / 31)

    def interpolate(field):
        plane = Image.fromarray(field)
        return np.asarray(
            plane.resize((4 * cols, 4 * rows), Image.Resampling.BILINEAR)
        )[:h, :w]

    factor = alpha / np.maximum(interpolate(cover), 1.0e-8)
    result = source.rgb.copy()
    for i in range(3):
        shift = interpolate(delta[..., i] * cover) * factor
        result[..., i] = np.clip(np.rint(source.rgb[..., i] + shift), 0, 255)
    return result, edited


class PhotoEditor(RegionModel):
    def edit(self, photo, command, mode="silhouette"):
        src = photo if isinstance(photo, Source) else prepare(photo, self.book)
        if mode not in MODES:
            raise ValueError("unknown selection method")
        query = parse(command, self.classes)
        trace = {
            "version": "photo-tint-1",
            "command": command,
            "query": query,
            "source_sha256": src.digest,
            "selector": mode,
        }
        if query is None:
            return src.rgb.copy(), {**trace, "status": "unsupported"}
        color, noun = query["source"], query["noun"]
        if mode == "global":
            alpha = shape.strength_map(src.rgb, color)
            proposal = {"noun_used": False}
        elif mode == "saliency":
            alpha, proposal = saliency.locate(src.rgb, color, noun, self)
        elif mode == "relative":
            if not hasattr(self, "reference"):
                self.reference = shape.Reference(self)
            alpha, proposal = shape.locate(
                src.rgb, color, noun, self, reference=self.reference
            )
        else:
            alpha, proposal = shape.locate(
                src.rgb, color, noun, self, use_atlas=mode == "silhouette"
            )
        out, grid = apply(src, alpha, query["target"])
        assert np.array_equal(grid[..., 3:], src.grid[..., 3:])
        assert np.array_equal(out[alpha == 0], src.rgb[alpha == 0])
        changes = np.any(src.grid != grid, axis=2)
        sample = None
        if changes.any():
            points = np.argwhere(changes)
            i, j = points[len(points) // 2]
            sample = {
                "yx": [int(i), int(j)],
                "before": src.grid[i, j].tolist(),
                "after": grid[i, j].tolist(),
            }
        trace.update(
            proposal=proposal,
            cells=int(changes.sum()),
            sample=sample,
            status="edited" if np.any(out != src.rgb) else "unchanged",
        )
        return out, trace
