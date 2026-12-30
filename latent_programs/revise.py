"""Feedback experiment. Refit a pattern only from training cells which use that role."""

import numpy as np
import torch

from codec import GAIN, normalize
from fit_vocabulary import project, tensor
from measure_vocabulary import BUDGET, allocate, enlarge, options
from vocabulary import RUN, books, decode, encode_tree, expand


def grid(x, levels, second):
    return [options(x, b, j, second) for j, b in enumerate(levels)]


def collect(x, layers, choices, levels, sums, hits):
    active = torch.ones_like(choices[-1], dtype=torch.bool)
    gain = tensor(GAIN)
    y = x.mean(-1)
    for j in range(3, -1, -1):
        s = 4 << j
        n = 128 // s
        a = y.view(-1, n, s, n, s).permute(0, 1, 3, 2, 4).reshape(-1, n, n, s * s)
        use = active & (choices[j] == (1 if j else 2))
        a = a[use]
        q = layers[j][1][use].long()
        a = a - a.mean(1, keepdim=True)
        if not j:
            a = a - levels[0][q[:, 3]] * gain[q[:, 4, None]]
        k = q[:, -2]
        sums[j].index_add_(0, k, a * gain[q[:, -1, None]])
        hits[j] += torch.bincount(k, minlength=256)
        active = (
            (active & (choices[j] < 0)).repeat_interleave(2, 1).repeat_interleave(2, 2)
        )


def fit(x):
    rules = dict(np.load(RUN / "vocabulary.npz"))
    base = books()
    levels = list(map(tensor, base))
    second = levels[0]
    for r in range(1, 4):
        sums = [torch.zeros_like(b) for b in levels]
        hits = [torch.zeros(256, device="cuda", dtype=torch.long) for _ in levels]
        for i in range(0, len(x), 192):
            a = tensor(x[i : i + 192])
            layers = grid(a, levels, second)
            _, _, choices = allocate(layers, BUDGET - 22)
            collect(a, layers, choices, levels, sums, hits)
        out = {}
        for j, sum_ in enumerate(sums):
            update = hits[j].cpu().numpy() >= 16
            target = normalize(sum_.cpu().numpy())
            out[f"hits{j}"] = hits[j].cpu().numpy()
            if j == 0:
                out["residual"] = np.rint(target * 32).clip(-127, 127).astype("int8")
                assert update.all()
                second = tensor(normalize(out["residual"]))
            else:
                key = f"g{j}"
                rules[key][update] = project(target[update], base[j - 1])
                out[key] = rules[key]
                base[j] = expand(base[j - 1], rules[key])
                levels[j] = tensor(base[j])
            print(r, j, "updated", update.sum(), flush=True)
        np.savez(RUN / f"revision{r}.npz", **out)


def evaluate(y):
    scores = {}
    original = books()
    checks = {}
    for r in range(1, 4):
        archive = np.load(RUN / f"revision{r}.npz")
        tables = [original[0]]
        for j in range(1, 4):
            tables.append(expand(tables[-1], archive[f"g{j}"]))
        levels = list(map(tensor, tables))
        extra = normalize(archive["residual"])
        second = tensor(extra)

        def measure(name, library, correction, charge):
            vals = []
            for i in range(0, len(y), 192):
                layers = grid(tensor(y[i : i + 192]), library, correction)
                rate, error, choices = allocate(
                    layers, BUDGET - int(np.ceil(8 * charge / len(y)))
                )
                vals.append(torch.stack([rate, error], 1).cpu().numpy())
                if i == 0:
                    tables = [a.cpu().numpy() for a in library]
                    extra = None if correction is None else correction.cpu().numpy()
                    for t in range(4):
                        codes = [
                            torch.cat([a[t, ..., None], b[t]], -1).cpu().numpy()
                            for a, (_, b) in zip(choices, layers)
                        ]
                        bits = encode_tree(codes, 3)
                        assert len(bits) == rate[t].item()
                        rec = decode(bits, tables, residual=extra)
                        np.testing.assert_allclose(
                            np.square(rec - y[t]).sum(), error[t].item(), rtol=2e-5
                        )
                        checks[f"{name}_{t}"] = np.packbits(
                            np.frombuffer(bits.encode(), dtype=np.uint8) - 48
                        )
                        checks[f"{name}_{t}_size"] = len(bits)
            scores[name] = np.vstack(vals)
            print(
                name,
                10 * np.log10(255**2 * 128**2 * 3 / scores[name][:, 1].mean()),
                flush=True,
            )

        measure(f"r{r}", levels, second, 9216 + 4096)
        if r == 3:
            measure("parents_only", levels, None, 9216)
            measure("second_only", list(map(tensor, original)), second, 9216 + 4096)
            measure(
                "resize_second",
                [levels[0]] + [enlarge(original[0], j) for j in range(1, 4)],
                second,
                4096,
            )
    np.savez_compressed(RUN / "revision_scores.npz", **scores)
    np.savez_compressed("extra.npz", **checks)


if __name__ == "__main__":
    data = np.load("cache/evolve.npz")
    fit(data["x"])
    evaluate(data["y"])
