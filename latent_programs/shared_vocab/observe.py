"""RGB observations to shared instance references. No filename or prompt cues."""

import cv2
import numpy as np
from PIL import Image, ImageOps

SIDE = 256


MIN_REGION_DICE = 0.955


def read_image(path):
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def frame(rgb):
    h, w, _ = rgb.shape
    f = SIDE / max(w, h)
    w, h = max(1, round(w * f)), max(1, round(h * f))
    return cv2.resize(
        rgb, (max(w, 1), max(h, 1)), interpolation=cv2.INTER_AREA
    ), np.array([(SIDE - w) / 2, (SIDE - h) / 2])


def box(mask):
    y, x = np.nonzero(mask)
    if len(x) == 0:
        return None
    return int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)


def framed_scene(rgb, mask):
    """A thin uniform frame can surround a full photograph.

    Look for a nearly rectangular foreground reaching all four sides, with
    edges spread across its interior. Keep isolated silhouettes and flat
    rectangular patches on the ordinary plain-background path.
    """
    h, w = mask.shape
    if min(h, w) < 36 or mask.mean() < 0.65:
        return False
    x, y, r, b = box(mask)
    if max(x / w, y / h, 1 - r / w, 1 - b / h) > 0.12:
        return False
    patch = mask[y:b, x:r]
    if patch.mean() < 0.85:
        return False
    tiles = cv2.resize(patch.astype("f"), (6, 6), interpolation=cv2.INTER_AREA)
    corners = tiles[[0, 0, -1, -1], [0, -1, 0, -1]]
    if np.count_nonzero(corners >= 0.5) < 3:
        return False
    gray = cv2.cvtColor(rgb[y:b, x:r], cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0.7), 40, 100)
    fractions = cv2.resize(
        (edges > 0).astype("f"), (6, 6), interpolation=cv2.INTER_AREA
    )
    return bool(np.count_nonzero(fractions[1:-1, 1:-1] > 0.025) >= 8)


def windows(mask):
    # Split at empty gutters only. The calibrated scene frame is never lost.
    def split(x, y, r, b, depth):
        part = mask[y:b, x:r]
        if int(part.sum()) < 25:
            return []
        candidates = []
        for axis in (0, 1):
            v = part.any(axis=axis)
            t = np.where(np.diff(np.r_[True, v, True].astype(int)) != 0)[0]
            for start, end in t.reshape(-1, 2):
                if end - start >= 5 and start > 3 and end < len(v) - 3:
                    candidates.append((end - start, axis, (start + end) // 2))
        if candidates and depth < 4:
            _, axis, cut = max(candidates)
            children = (
                [mask[y:b, x : x + cut], mask[y:b, x + cut : r]]
                if not axis
                else [mask[y : y + cut, x:r], mask[y + cut : b, x:r]]
            )
            if min(int(c.sum()) for c in children) > 32:
                result = []
                for i, child in enumerate(children):
                    a, c, d, e = box(child)
                    u = x + (i * cut if not axis else 0)
                    v = y + (i * cut if axis else 0)
                    result.extend(split(u + a, v + c, u + d, v + e, depth + 1))
                return result
        return [(x, y, r, b)]

    outer = box(mask)
    return split(*outer, 0) if outer else []


def normalize(pixels, mask):
    a, b, r, t = box(mask)
    img = pixels[b:t, a:r]
    alpha = mask[b:t, a:r].astype("f")
    h, w = alpha.shape
    scale = 46 / max(h, w)
    u, v = max(1, round(w * scale)), max(1, round(h * scale))
    field = np.zeros((48, 48, 4), np.float32)
    y, x = (48 - v) // 2, (48 - u) // 2
    src = np.dstack([img / 255, alpha]).astype("f")
    field[y : y + v, x : x + u] = cv2.resize(src, (u, v), interpolation=cv2.INTER_AREA)
    field = cv2.GaussianBlur(field, (5, 5), 1.0)
    return field


def overlap(a, b):
    x, y, r, t = a
    u, v, w, h = b
    intersection = max(0, min(w, r) - max(x, u)) * max(0, min(t, h) - max(y, v))
    return intersection / max(1, min((r - x) * (t - y), (w - u) * (h - v)))


def compatible(view):
    # Flat or very thin prototypes do not have stable photometric landmarks.
    mask = view[:, :, 3] > 180
    gray = cv2.cvtColor(view[:, :, :3], cv2.COLOR_RGB2GRAY)
    return mask.sum() >= 240 and gray[mask].std() > 16


def detect(field, view, side):
    # Normalized cross correlation using only occupied samples. OpenCV's
    # masked CCOEFF is unstable on constant windows, so compute its moments.
    patch = cv2.resize(view, (side, side), interpolation=cv2.INTER_AREA)
    crop = box(patch[:, :, 3] > 110)
    if not crop:
        return []
    x, y, r, b = crop
    patch = patch[y:b, x:r]
    if min(patch.shape[:2]) < 9 or any(
        u > v for u, v in zip(patch.shape[:2], field[0].shape)
    ):
        return []
    mask = (patch[:, :, 3] > 180).astype("f")
    pixels = mask.sum()
    if pixels < 100:
        return []
    gray = cv2.cvtColor(patch[:, :, :3], cv2.COLOR_RGB2GRAY).astype("f")
    kernel = (gray - (gray * mask).sum() / pixels) * mask
    length = np.linalg.norm(kernel)
    if length < 1:
        return []
    kernel /= length
    candidates = []
    for mirror in [False, True]:
        if mirror:
            kernel, mask = kernel[:, ::-1].copy(), mask[:, ::-1].copy()
        corr = lambda a, k: cv2.matchTemplate(a, k, cv2.TM_CCORR)
        centered = corr(field[0], kernel)
        variance = corr(field[1], mask) - corr(field[0], mask) ** 2 / pixels
        scores = centered / np.sqrt(np.maximum(variance, pixels * 16**2))
        _, score, _, (i, j) = cv2.minMaxLoc(scores)
        if score < 0.59:
            continue
        obs = field[2][j : j + b - y, i : i + r - x][mask > 0].astype("f")
        proto = patch[:, :: -1 if mirror else 1, :3][mask > 0].astype("f")
        mae = np.abs(obs - proto).mean()
        delta = np.abs(obs.mean(0) - proto.mean(0)).mean()
        adjusted = 0.64 * score + 0.36 * np.exp(-(mae + delta) / 52.0)
        score = float(adjusted)
        dx = side - r if mirror else x
        candidates.append(
            (
                score,
                mirror,
                [i + side / 2 - dx, j + side / 2 - y],
                (i, j, i + r - x, j + b - y),
            )
        )
    return candidates


class Observer:
    def __init__(self, library):
        self.library = library
        self.rows, self.views = library.index()
        self.norms = np.stack(
            [normalize(im[:, :, :3], im[:, :, 3] > 100) for im in self.views]
        )
        self.alpha = np.ascontiguousarray(
            self.norms[:, :, :, 3].reshape(len(self.rows), -1)
        )
        self.area = (self.alpha**2).sum(1)
        self.spread = np.array(
            [
                np.std(cv2.cvtColor(v[:, :, :3], cv2.COLOR_RGB2GRAY)[v[:, :, 3] > 200])
                for v in self.views
            ]
        )
        self.textured = [
            i
            for i, (row, im) in enumerate(zip(self.rows, self.views))
            if row["variant"] != "sketch" and compatible(im)
        ]

    def similarity(self, obs):
        b = np.ascontiguousarray(obs[:, :, 3]).ravel()
        intersection = self.alpha @ b
        return 2 * intersection / (self.area + b @ b), intersection

    def support(self, rgb):
        """Require both local silhouette and appearance agreement for a region."""
        from vocab_evidence.saliency import masks

        regions = masks(rgb)
        best = None
        for mask in regions:
            x, y, r, t = box(mask)
            img = normalize(rgb, mask)
            for flip, obs in [(False, img), (True, img[:, ::-1])]:
                shape, _ = self.similarity(obs)
                for i in np.argsort(-shape):
                    if shape[i] < MIN_REGION_DICE:
                        break
                    if "part" in self.rows[i]:
                        continue
                    alpha = obs[:, :, 3] * self.norms[i, :, :, 3]
                    mae = (
                        np.abs(obs[:, :, :3] - self.norms[i, :, :, :3]).mean(2) * alpha
                    ).sum() / alpha.sum()
                    if mae > 0.09:
                        continue
                    candidate = (
                        float(shape[i]),
                        int(i),
                        flip,
                        [(x + r) / 2, (y + t) / 2],
                        max(r - x, t - y),
                        (x, y, r, t),
                        float(mae),
                    )
                    if best is None or candidate[0] > best[0]:
                        best = candidate
                    break
        return best, len(regions)

    def isolate(self, rgb, mask):
        candidates = []
        pieces = windows(mask)
        # Multipart subjects such as skis contain their own empty gutters.
        if len(pieces) > 1:
            pieces.append(box(mask))
        for x, y, r, t in pieces:
            local = mask[y:t, x:r]
            pixels = rgb[y:t, x:r]
            image = normalize(pixels, local)
            interior = cv2.erode(local.astype("uint8"), np.ones((5, 5), np.uint8)) > 0
            flat = (
                interior.sum() > 100
                and cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)[interior].std() < 3
            )
            choices = []
            for mirror, obs in [(False, image), (True, image[:, ::-1])]:
                a = self.norms[:, :, :, 3]
                b = obs[:, :, 3]
                shape, intersection = self.similarity(obs)
                color = np.abs(self.norms[:, :, :, :3] - obs[:, :, :3]).mean(3)
                error = (color * a * b).sum((1, 2)) / np.maximum(1.0, intersection)
                values = shape - 0.36 * error
                if flat:
                    values -= np.clip(self.spread - 12, 0, 52) / 110
                for i in values.argsort()[-5:]:
                    choices.append((float(values[i]), int(i), mirror))
            seen = set()
            for score, i, mirror in sorted(choices, reverse=True):
                row = self.rows[i]
                if row["concept"] in seen:
                    continue
                seen.add(row["concept"])
                candidates.append(
                    (
                        score,
                        i,
                        mirror,
                        [(x + r) / 2, (y + t) / 2],
                        max(r - x, t - y),
                        (x, y, r, t),
                    )
                )
        return candidates

    def scan(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f")
        candidates = []
        f = 188.0 / max(gray.shape)
        small = cv2.resize(
            rgb,
            tuple(np.maximum(1, np.round(np.array(gray.shape[::-1]) * f)).astype(int)),
            interpolation=cv2.INTER_AREA,
        )
        a = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype("f")
        # The short side rounds to an integer. Use the actual resize on each
        # axis when mapping the measured box back to the observation.
        box_scale = np.tile(np.divide(rgb.shape[1::-1], small.shape[1::-1]), 2)
        field = (a, a * a, small)
        for i in self.textured:
            view = self.views[i]
            for side in (29, 35, 42, 50, 60, 72, 86, 103, 124, 149, 179, 208):
                for score, flip, pos, bounds in detect(field, view, side):
                    candidates.append(
                        (
                            score,
                            i,
                            flip,
                            np.array(pos) / f,
                            side * 230 / (256 * f),
                            np.array(bounds) * box_scale,
                        )
                    )
        return candidates

    def repeated_part(self, proposal, accepted, proposals):
        # A partial view alone is ambiguous. Look for a second, displaced
        # copy with both a matching child and a locally consistent whole.
        score, i, flip, pos, size, _bounds = proposal
        row = self.rows[i]
        if score < 0.635 or not row.get("part"):
            return False
        root = {k: v for k, v in row.items() if k != "part"}
        if not any(self.rows[j] == root for _, j, *_ in accepted):
            return False
        spec = self.library.concepts[row["concept"]]["variants"][row["variant"]]
        child = spec["parts"][row["part"]]
        scale = size / child["span"]
        predicted = pos + (np.array(spec["center"]) - child["center"]) * scale * [
            -1 if flip else 1,
            1,
        ]
        span = spec["span"] * scale
        return any(
            self.rows[j] == root
            and f == flip
            and s >= 0.63
            and 0.52 * span <= w <= 1.6 * span
            and np.linalg.norm(c - predicted) < span * 0.24
            for s, j, f, c, w, _ in proposals
        )

    def encode(
        self,
        rgb,
        *,
        evidence=False,
        include_unverified=False,
        detail=False,
        parts=0,
        refine_frames=True,
    ):
        from vocab_evidence.features import content_box

        from .grounding import source_map

        crop = content_box(rgb)
        x, y, right, bottom = crop
        observed, offset = frame(rgb[y:bottom, x:right])
        trace = {}
        border = np.concatenate(
            [
                observed[:3].reshape(-1, 3),
                observed[-3:].reshape(-1, 3),
                observed[:, :3].reshape(-1, 3),
                observed[:, -3:].reshape(-1, 3),
            ]
        )
        color = np.median(border, axis=0)
        deviation = np.max(abs(border - color), axis=1)
        plain = bool(np.quantile(deviation, 0.85) < 16)
        # Preserve pale details on perfectly uniform backgrounds.
        limit = 6 if np.quantile(deviation, 0.95) < 2 else 20
        mask = np.max(abs(observed - color), axis=2) > limit
        framed = plain and framed_scene(observed, mask)
        if framed:
            plain = False
        proposals = self.isolate(observed, mask) if plain else self.scan(observed)
        accepted = []
        diagnostics = []
        latent = {
            "vocabulary": self.library.version,
            "background": color.round().astype(int).tolist(),
            "instances": [],
        }
        for score, i, mirror, center, size, bounds in sorted(
            proposals, key=lambda x: -x[0]
        ):
            if any(overlap(bounds, other[-1]) > 0.42 for other in accepted):
                continue
            row = self.rows[i].copy()
            part = row.get("part")
            threshold = (
                0.845 if plain else (0.88 if size < 85 else (0.76 if part else 0.82))
            )
            if (
                plain
                and score < 0.92
                and any(
                    j != i and np.array_equal(bounds, b) and abs(s - score) < 0.02
                    for s, j, _, _, _, b in proposals
                )
            ):
                threshold = 0.92
            joint = (
                not plain
                and score < threshold
                and self.repeated_part(
                    (score, i, mirror, center, size, bounds), accepted, proposals
                )
            )
            keep = bool(score >= threshold or joint)
            diagnostics.append(
                {
                    **row,
                    "score": round(score, 4),
                    "accepted": keep,
                    "threshold": threshold,
                    "repeat_support": joint,
                    "bounds": (np.array(bounds) + np.tile(offset, 2)).round(2).tolist(),
                }
            )
            if keep:
                trace[f"/instances/{len(accepted)}"] = {
                    "method": "silhouette" if plain else "masked-correlation",
                    "box": bounds,
                    **({"matched_part": part} if part else {}),
                }
                accepted.append((score, i, mirror, center, size, bounds))
                center = np.array(center) + offset
                if part and not plain:
                    # Infer the full pose from a partial match, preserving
                    # the original local offset of the matched child.
                    spec = self.library.concepts[row["concept"]]["variants"][
                        row["variant"]
                    ]
                    child = spec["parts"][row.pop("part")]
                    scale = size / child["span"]
                    center += (
                        (np.array(spec["center"]) - child["center"])
                        * scale
                        * [-1 if mirror else 1, 1]
                    )
                    size = spec["span"] * scale
                row.update(
                    position=center.round(3).tolist(),
                    size=round(float(size), 3),
                    mirror=mirror,
                )
                latent["instances"].append(row)
            if len(accepted) >= 16:
                break
        meta = {
            "decision": "matches" if accepted else "unknown",
            "method": "silhouette" if plain else "masked-correlation",
            "vocabulary": self.library.version,
            "indexed": len(self.rows),
            "tested": len(self.rows) if plain else len(self.textured),
            "candidates": [
                r for j, r in enumerate(diagnostics) if j < 8 or r["accepted"]
            ],
        }
        if framed:
            meta["framed_scene"] = True
        photographic = not plain or (
            not accepted and mask.any() and np.max(np.std(observed[mask], axis=0)) > 8
        )
        if photographic and not accepted:
            best, n = self.support(observed)
            meta["regions"] = n
            if n:
                meta["tested"] = len(self.rows)
            if best:
                score, i, flip, center, size, bounds, mae = best
                meta["region_match"] = {
                    **self.rows[i],
                    "dice": round(score, 4),
                    "threshold": MIN_REGION_DICE,
                    "color_error": round(mae, 4),
                    "accepted": True,
                    "bounds": (np.array(bounds) + np.tile(offset, 2)).round(2).tolist(),
                }
                meta.update(decision="matches", method="shape-and-color")
                trace["/instances/0"] = {"method": meta["method"], "box": bounds}
                latent["instances"].append(
                    {
                        **self.rows[i],
                        "position": (np.array(center) + offset).round(3).tolist(),
                        "size": size,
                        "mirror": flip,
                    }
                )
        if not plain and meta["method"] == "shape-and-color":
            from .environment import check_proposal

            test = check_proposal(self.library, latent, observed, offset)
            meta["placement_check"] = {**test, "proposals": latent["instances"]}
            if not test["accepted"] and not include_unverified:
                meta["decision"] = "unverified"
                latent["instances"] = []
                trace.clear()
            elif not test["accepted"]:
                trace["/instances/0"]["unverified"] = True

        def finish():
            if evidence or photographic:
                from vocab_evidence import summarize

                meta["global_evidence"] = summarize(latent, meta["source"])
            return latent, meta

        if not detail:
            from .environment import visible_frame
            from .structure import structural_latent

            visible = visible_frame(self.library, latent, observed.shape[:2], offset)
            latent = structural_latent(
                self.library.version,
                latent["instances"],
                observed,
                offset,
                visible,
                trace,
            )
            meta["encoding"] = "structure"
            meta["source"] = source_map(rgb, crop, observed, offset, trace, latent)
            # A single frame is weak evidence. Let independent part relations
            # support a room reading even if no closed frames survive.
            if refine_frames and photographic and not latent["instances"]:
                from .frames import outline_encoding

                candidate, source = outline_encoding(
                    rgb, self.library.version, rules=True
                )
                tests = source["rule_tests"]
                meta["rule_tests"] = tests
                named = any(
                    p.get("role") for p in candidate["structure"].get("pieces", [])
                )
                if named or (
                    tests.get("frames", 0) >= 3
                    and len(latent["structure"].get("panels", [])) >= 2
                ):
                    latent, meta["source"] = candidate, source
                    meta["geometry"] = "RGB rules" if named else "closed frames"
                    if named:
                        meta.update(decision="rules", method="RGB rules")
            if any("motif" in c["variants"] for c in self.library.concepts.values()):
                from .motifs import attach

                meta["residual_matches"] = attach(
                    rgb, latent, meta["source"], self.library.concepts
                )
                if meta["residual_matches"] and meta["decision"] != "matches":
                    meta["decision"] = "motifs"
            if parts:
                from .faces import attach as add_surfaces

                meta["surfaces"] = add_surfaces(rgb, latent, meta["source"], parts)
            return finish()
        if parts:
            raise ValueError("Surface discovery requires the structural encoder")
        meta["encoding"] = "detail"
        if photographic:
            from .environment import fit_environment, visible_frame

            visible = visible_frame(self.library, latent, observed.shape[:2], offset)
            env = fit_environment(observed, offset, visible)
            if env:
                latent["environment"] = env
                latent["frame"] = [
                    *offset.tolist(),
                    observed.shape[1],
                    observed.shape[0],
                ]
                meta["environment"] = {
                    "observed_fraction": round(float(visible.mean()), 4),
                    "regions": len(env.get("regions", [])),
                }
        meta["source"] = source_map(rgb, crop, observed, offset, trace, latent)
        return finish()
