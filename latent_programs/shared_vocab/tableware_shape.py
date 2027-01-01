"""Independent place settings, their support and upright stemmed glasses."""

import numpy as np

from . import goblet_shape, plate_shape
from .shape_search import insert_families

insert = insert_families

TABLE_RULE = "round edge enclosing separated place settings"


def detect(gray):
    if min(gray.shape) < 10:
        return []
    found = []
    plates = plate_shape.detect(gray)
    dims = gray.shape[::-1]
    surface = plate_shape.table(gray, [q for _, q in plates])
    if surface:
        score, poly = surface
        found.append(
            (
                score,
                [("dining_table", poly / dims)],
                TABLE_RULE,
                {"settings": len(plates)},
            )
        )
    for score, q in plates:
        found.append((score, [("plate", np.asarray(q) / dims)], plate_shape.RULE, {}))
    found.extend(goblet_shape.detect(gray))
    return found
