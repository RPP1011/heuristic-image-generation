"""A conditioned color and texture field compiled into ordinary editable cells."""

from collections import defaultdict
from functools import lru_cache, partial

import cv2
import numpy as np

from affinity.generate import compose
from contours.focus import links
from discovery.geometry import basis, body, component
from discovery.learn import quantize
from quality.generate import main
from referents.generate import ROOT as OLD

from .data import ROOT
from .haar import LEVELS, merge, orient, prediction


@lru_cache(maxsize=2)
def vocabulary(lessons=True):
    vocab = defaultdict(list)
    for phase in ["base", "lessons"] if lessons else ["base"]:
        with (
            np.load(ROOT / (phase + ".npz")) as bg,
            np.load(OLD / (phase + ".npz")) as src,
        ):
            assert np.array_equal(bg["words"], src["words"])
            assert not set(src["words"]) & vocab.keys()
            for word, state, binding, color, energy in zip(
                src["words"],
                src["params"],
                src["bindings"],
                bg["layout"],
                bg["energy"],
                strict=True,
            ):
                vocab[str(word)].append((state, (color, energy), binding))
    return dict(vocab)


def sample(factor, rms, rng):
    n = len(factor)
    # Modulate the local conditional covariance by the independent, broad
    # texture estimate. Leave the directional ratios in the learned factor.
    target = cv2.resize(rms, (n, n), interpolation=cv2.INTER_LINEAR)
    expected = np.sqrt((factor**2).sum((2, 3)) / 3)
    amount = np.sqrt((target + 0.5) / (expected + 0.5)).clip(0.45, 2.4)
    noise = rng.standard_normal((n, n, 3), dtype=np.float32)
    value = np.einsum("yxij,yxj->yxi", factor, noise)
    return 0.86 * amount[..., None] * value


def field(contexts, exposure, tint, seed, draw):
    layout, energy = zip(*contexts, strict=True)
    surface = np.mean(layout, axis=0, dtype="f")
    scale = np.sqrt(np.mean(np.square(np.float32(energy) / 4), axis=0))
    rng = np.random.default_rng([seed, 88123])
    for i, n in enumerate(LEVELS):
        assert n == len(surface)
        detail, factor, vertical = prediction(surface)
        if draw:
            # A neutral luminance innovation across all three color channels.
            detail += sample(factor, scale[:, :, i], rng)[..., None]
        surface = merge(surface, orient(detail, vertical)).clip(0, 255)
    return np.clip(surface * np.float32(exposure) + np.float32(tint) * 255 / 31, 0, 255)


def backdrop(contexts, exposure, tint, seed, draw):
    image = field(contexts, exposure, tint, seed, draw)
    return compile_field(image)


def compile_field(image):
    grid = quantize(
        image, np.ones(image.shape[:2], "f"), links(), basis()[0].reshape(64, 16)
    )
    return body(
        128,
        128,
        [
            component(v[0], 4 * x - 126, 4 * y - 126, 4, 4, 0, v[1:4], v[4:7])
            for y, row in enumerate(grid)
            for x, v in enumerate(row)
        ],
    )


def plan(prompt, seed=23, lessons=True, *, corrected=False, draw=True):
    return compose(
        prompt,
        seed,
        vocabulary(lessons),
        corrected,
        backdrop=partial(backdrop, seed=seed, draw=draw),
    )


if __name__ == "__main__":
    main(plan)
