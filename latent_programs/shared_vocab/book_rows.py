"""Connect adjacent shelf segments without counting the gaps as books."""


from . import spine_shape


def adjacent(a, b):
    lo, hi = a.min(0), a.max(0)
    start, end = b.min(0), b.max(0)
    overlap = min(hi[0], end[0]) - max(lo[0], start[0])
    gap = max(start[1] - hi[1], lo[1] - end[1], 0)
    return overlap >= 0.25 * min(hi[0] - lo[0], end[0] - start[0]) and gap <= 2 * max(
        hi[1] - lo[1], end[1] - start[1]
    )


def group(segments):
    remaining = [(s, p[0][1]) for s, p in segments]
    while remaining:
        # First row anchors the transform. Other rows follow it, without a
        # filled rectangle connecting them through empty space or furniture.
        cluster = [remaining.pop(0)]
        for _, q in cluster:
            other = []
            for score, poly in remaining:
                if adjacent(q, poly):
                    cluster.append((score, poly))
                else:
                    other.append((score, poly))
            remaining = other
        if len(cluster) < 2:
            continue
        cluster.sort(key=lambda item: item[1][:, 1].min())
        yield (
            min(s for s, _ in cluster),
            [
                ("book_row" if j else "book_group", q)
                for j, (_, q) in enumerate(cluster)
            ],
        )


def propose(gray):
    yield from group(spine_shape.propose(gray))
