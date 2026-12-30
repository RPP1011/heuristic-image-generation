"""Matched-budget quadtree encoding, held-out evaluation and a missing-quadrant probe."""

import json
from collections import defaultdict

import numpy as np
import torch

from codec import GAIN, manual, normalize
from fit_vocabulary import tensor
from vocabulary import RUN, books, decode, encode_tree

BUDGET = 1024 * 27
PIXELS = 128**2


def options(x, book, j, residual=None):
    s = 4 << j
    n = 128 // s
    a = x.view(-1, n, s, n, s, 3).permute(0, 1, 3, 2, 4, 5).reshape(-1, n, n, s * s, 3)
    q = (a.mean(-2) * (31 / 255)).round()
    base = q.unsqueeze(-2) * (255 / 31)
    ac = a.mean(-1)
    ac = ac - ac.mean(-1, keepdim=True)

    def err(recon):
        return (a - recon.clamp(0, 255)).square().sum((-2, -1))

    errors = [err(base)]
    gains = tensor(GAIN)
    entries = []
    reconstruction = base
    for slot in range(1 if j else 2):
        if slot and residual is not None:
            book = residual
        value, key = (ac @ book.T / (s * s)).max(-1)
        level = torch.bucketize(value, (gains[1:] + gains[:-1]) / 2, right=True)
        entries.extend([key, level])
        delta = book[key] * gains[level].unsqueeze(-1)
        reconstruction = reconstruction + delta.unsqueeze(-1)
        errors.append(err(reconstruction))
        ac = ac - delta
    codes = torch.cat([q, torch.stack(entries, -1)], -1).short()
    return errors, codes


def pool(x):
    b, n, _ = x.shape
    return x.view(b, n // 2, 2, n // 2, 2).sum((2, 4))


def decide(layers, lam, flat=False):
    choices = []
    prev_rate = prev_error = None
    for j, (errors, _) in enumerate(layers):
        error = errors[0]
        rate = torch.full_like(error, 16 + bool(j))
        choice = torch.zeros_like(rate, dtype=torch.int16)
        if not j or not flat:
            for k, e in enumerate(errors[1:], 1):
                cost = 17 + 12 * k
                take = e + lam * cost < error + lam * rate
                error = torch.where(take, e, error)
                rate = torch.where(take, cost, rate)
                choice = torch.where(take, k, choice)
        if j:
            split_cost = pool(prev_rate) + 1
            split_err = pool(prev_error)
            split = split_err + lam * split_cost < error + lam * rate
            rate = torch.where(split, split_cost, rate)
            error = torch.where(split, split_err, error)
            choice = torch.where(split, -1, choice)
        prev_rate, prev_error = rate, error
        choices.append(choice)
    return rate.sum((1, 2)), error.sum((1, 2)), choices


def allocate(layers, cap, flat=False):
    ref = layers[0][0][0][:, :1, :1]
    lo, hi = torch.zeros_like(ref), torch.full_like(ref, 1e6)
    # Search per photo. Pick the feasible side of each discrete rate jump.
    for _ in range(25):
        mid = (lo + hi) * 0.5
        rate, _, _ = decide(layers, mid, flat)
        over = (rate > cap)[:, None, None]
        lo = torch.where(over, mid, lo)
        hi = torch.where(over, hi, mid)
    rate, error, choices = decide(layers, hi, flat)
    assert (rate <= cap).all()
    return rate, error, choices


def counts(layers, choices):
    active = torch.ones_like(choices[-1], dtype=torch.bool)
    out = {}
    for j in reversed(range(len(choices))):
        choice = choices[j]
        keys = layers[j][1][..., 3].long()
        take = active & (choice > 0)
        hist = torch.bincount(keys[take], minlength=256)
        out[j] = (
            torch.cat(
                [
                    hist,
                    (active & (choice == 0)).sum()[None],
                    (active & (choice == 2)).sum()[None],
                ]
            )
            .cpu()
            .numpy()
        )
        active = (active & (choice < 0)).repeat_interleave(2, 1).repeat_interleave(2, 2)
    return out


def probe(x, levels, controls):
    result = {}
    for j in range(1, 4):
        s = 4 << j
        n = 128 // s
        # Bottom right pixels never enter the selector or amplitude fit.
        raw = (
            x.mean(-1).reshape(-1, n, s, n, s).permute(0, 1, 3, 2, 4).reshape(-1, s * s)
        )

        def split(a, s=s):
            z = (
                a.reshape(-1, 2, s // 2, 2, s // 2)
                .transpose(2, 3)
                .reshape(len(a), 4, -1)
            )
            return z[:, :3].flatten(1), z[:, 3]

        visible, target = split(raw)
        mu = visible.mean(-1, keepdim=True)
        v = visible - mu
        keep = v.square().mean(-1) > 16

        def save(name, pred, target=target, keep=keep, s=s):
            se = (pred.clip(0, 255) - target[keep]).square().mean(-1)
            result[f"{s}_{name}"] = [se.double().sum().item(), len(se)]

        save("mean", mu[keep])
        for name, level in [
            ("learned", levels[j]),
            *[(k, l[j]) for k, l in controls.items()],
        ]:
            seen, missing = split(level)
            avg = seen.mean(-1, keepdim=True)
            std = (seen - avg).norm(dim=1, keepdim=True).clamp_min(1e-6)
            val, idx = (v[keep] @ ((seen - avg) / std).T).max(1)
            save(
                name,
                mu[keep] + val.clamp_min(0)[:, None] * (missing - avg)[idx] / std[idx],
            )
    return result


def enlarge(base, j):
    from torch.nn.functional import interpolate

    return tensor(
        normalize(
            interpolate(
                tensor(base).reshape(-1, 1, 4, 4),
                scale_factor=2**j,
                mode="bilinear",
                align_corners=False,
            )
            .flatten(1)
            .cpu()
            .numpy()
        )
    )


def run():
    dataset = np.load("cache/evolve.npz")
    y = dataset["y"]
    levels = books()
    learned = list(map(tensor, levels))
    controls = {
        k: [learned[0]] + [enlarge(b, j) for j in range(1, 4)]
        for k, b in [("analytic", manual()), ("resize", levels[0])]
    }
    stats = defaultdict(list)
    usage = defaultdict(lambda: np.zeros((4, 258), np.int64))
    probes = defaultdict(lambda: np.zeros(2))
    samples = {}
    for i in range(0, len(y), 192):
        x = tensor(y[i : i + 192])
        grid = [options(x, b, j) for j, b in enumerate(learned)]
        for k, v in probe(x, learned, controls).items():
            probes[k] += v

        def score(name, layers, charge=0, i=i):
            cap = BUDGET - int(np.ceil(charge / len(y)))
            rate, err, choice = allocate(layers, cap, name == "flat")
            stats[name].append(torch.stack([rate, err], 1).cpu().numpy())
            for j, h in counts(layers, choice).items():
                usage[name][j] += h
            if i == 0 and name.startswith("g"):
                for t in range(4):
                    codes = [
                        torch.cat([a[t, ..., None], b[t]], -1).cpu().numpy()
                        for a, (_, b) in zip(choice, layers)
                    ]
                    bits = encode_tree(codes, len(layers) - 1)
                    assert len(bits) == int(rate[t])
                    rec = decode(bits, levels[: len(layers)])
                    np.testing.assert_allclose(
                        np.square(rec - y[t]).sum(), err[t].item(), rtol=2e-5
                    )
                    samples[f"{name}_{t}"] = np.packbits(
                        np.frombuffer(bits.encode(), dtype=np.uint8) - 48
                    )
                    samples[f"{name}_{t}_size"] = len(bits)
                    if name == "g3":
                        for j, a in enumerate(codes):
                            samples[f"grid{t}_{j}"] = a

        stats["original"].append(
            torch.stack(
                [
                    torch.full_like(grid[0][0][1][:, 0, 0], BUDGET),
                    grid[0][0][1].sum((1, 2)),
                ],
                1,
            )
            .cpu()
            .numpy()
        )
        for depth in range(4):
            score(f"g{depth}", grid[: depth + 1], depth * 256 * 4 * 3 * 8)
        score("flat", grid)
        for k, l in controls.items():
            score(k, [grid[0]] + [options(x, b, j) for j, b in enumerate(l) if j])
        if i % 960 == 0:
            print("evaluated", i + len(x), flush=True)
    results = {k: np.concatenate(v) for k, v in stats.items()}
    np.savez_compressed(RUN / "evolution_scores.npz", **results, ids=dataset["ids"])
    np.savez_compressed("examples.npz", **samples, original=y[:4])
    record = {
        "fit": len(dataset["x"]),
        "validation": len(y),
        "metrics": {},
        "probe": {},
        "usage": {k: v.tolist() for k, v in usage.items()},
    }
    for name, val in results.items():
        mse = val[:, 1].astype(float).mean() / (PIXELS * 3)
        charge = (int(name[-1]) if name.startswith("g") else 0) * 256 * 4 * 3 * 8
        record["metrics"][name] = {
            "psnr": float(10 * np.log10(255**2 / mse)),
            "mse": mse,
            "mean_bits": float(val[:, 0].mean(dtype=float)),
            "model_bits": charge,
        }
    for name, (err, count) in probes.items():
        record["probe"][name] = {"rmse": float(np.sqrt(err / count)), "n": int(count)}
    print(record["metrics"], record["probe"])
    (RUN / "evolution.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    run()
