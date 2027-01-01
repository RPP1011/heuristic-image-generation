"""Compare pooled and spatial measurements on the same candidate regions."""

import numpy as np

from . import bridge_regions, edge_layout, region_primitives, region_profiles


def measure(gray):
    base = region_primitives.boxes(gray)
    rects = np.vstack([base, bridge_regions.search(gray, len(base))])
    fields = region_primitives.measurements(gray, rects)
    fields.update(region_profiles.profiles(gray, rects))
    width = len(fields)
    fields.update(edge_layout.layout(gray, rects))
    return rects, list(fields), width, np.stack(list(fields.values()), axis=1)
