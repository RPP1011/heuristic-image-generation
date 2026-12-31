"""Share latent texture along predicted boundaries before quantization."""

from functools import partial

import cv2
import numpy as np

from affinity.generate import compose
from quality.generate import main

from .data import ROOT as BASE
from .generate import compile_field, field, vocabulary

ROOT = BASE / "guided"


def diffuse(mean, delta, guided):
    guide = cv2.GaussianBlur(mean, (0, 0), 1.15)
    edges = []
    for axis in (0, 1):
        d = np.diff(guide, axis=axis)
        cost = (d * d).mean(2)
        conductance = 1 / (1 + cost / 27.0) if guided else np.ones_like(cost)
        edges.append((0.21 * conductance)[..., None])
    vertical, horizontal = edges
    state = delta.copy()
    for _ in range(14):
        # Antisymmetric flux at each shared edge conserves total radiance.
        dy = np.diff(state, axis=0) * vertical
        dx = np.diff(state, axis=1) * horizontal
        state[1:] -= dy
        state[:-1] += dy
        state[:, 1:] -= dx
        state[:, :-1] += dx
    return state


def rms(x):
    return float(np.sqrt((x * x).mean(dtype=float)))


def blend(mean, sampled, guided):
    delta = sampled - mean
    target = 0.45 * rms(delta)
    shared = diffuse(mean, delta, guided)
    value = shared * np.float32(target / max(rms(shared), 1e-8))
    actual = rms(value)
    assert abs(actual - target) < 1e-4
    return (mean + value).clip(0, 255), target, actual


def background(contexts, exposure, tint, seed, guided, measure):
    mu = field(contexts, exposure, tint, seed, False)
    sampled = field(contexts, exposure, tint, seed, True)
    values, target, actual = blend(mu, sampled, guided)
    if measure is not None:
        measure.extend([target, actual])
    return compile_field(values)


def plan(prompt, seed=23, lessons=True, *, corrected=False, guided=True, measure=None):
    return compose(
        prompt,
        seed,
        vocabulary(lessons),
        corrected,
        backdrop=partial(background, seed=seed, guided=guided, measure=measure),
    )


if __name__ == "__main__":
    main(plan)
