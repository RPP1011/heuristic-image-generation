"""Local prototype level sets from exactly the original range records."""

import numpy as np
from scipy.ndimage import binary_fill_holes, label

from . import mesh
from .mesh import LEVEL
from .range_words import unpack


def field(model, record, sub):
    """Tighten the density cutoff without splitting one connected part."""
    grid = mesh.density(model, record, sub)
    # Prefer a narrower support in bulky parts. Preserve any slender parts
    # at the original level, where there is less leeway for surface erosion.
    width = record[3:6] - record[:3] + 1
    threshold = LEVEL
    if width.min() >= 4:
        for level in (0.5, 0.35):
            if label(grid > level)[1] == 1:
                threshold = level
                break
    values = np.minimum(2 * LEVEL, grid * (LEVEL / threshold))
    # Prevent internal void walls from becoming separate closed meshes.
    inside = values > LEVEL
    holes = binary_fill_holes(inside) & ~inside
    values[holes] = 2 * LEVEL
    return values


def fused(model, raw, sub):
    """Guard against extra mesh components between independently decoded parts.

    Return the original closed mesh if shrinking an interface splits the object
    or yields an invalid mesh. A connected surface can still be inaccurate.
    """
    records, _ = unpack(raw)
    baseline = mesh.fused_skin(
        records, (mesh.field(model, r, sub) for r in records), sub
    )
    fields = [field(model, r, sub) for r in records]
    try:
        tighter = mesh.fused_skin(records, fields, sub)
    except ValueError:
        return baseline
    return tighter if tighter.body_count <= baseline.body_count else baseline


def half(model, record, sub):
    """A single peak-relative threshold, without any component check."""
    return np.minimum(2 * LEVEL, mesh.density(model, record, sub) * (LEVEL / 0.5))
