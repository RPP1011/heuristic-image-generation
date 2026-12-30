"""Describe matched neighborhoods after the choices are fixed. Does not train a model."""

import json
from pathlib import Path
import numpy as np
import torch as t
from motifs import K, indices, load, root, order, split, representations, posterior, log


def main():
    assert Path("motif_choice.json").is_file()
    mix = load("motifs")["motif"]
    model = load("motifs")
    ix, r = indices()
    slots = t.cat([ix, ix[:, [2, 1, 0, 5, 4, 3, 8, 7, 6]]])
    rad = r.repeat(2)
    scales = t.eye(3, device="cuda")[rad - 1]
    mass = t.zeros(K, device="cuda")
    separation = t.zeros((K, 81), device="cuda")
    at_scale = t.zeros((K, 3), device="cuda")
    hits = t.zeros((1000, K), device="cuda")
    n = t.zeros(1000, device="cuda")
    effective = t.zeros(K, device="cuda")
    for i in order:
        x = t.as_tensor(np.load(root / f"{i}cells.npy"), device="cuda")
        y = t.as_tensor(
            np.load(root / f"{i}y.npy")[split(i)[2]], dtype=t.long, device="cuda"
        )
        _, z = representations(x, model)
        z = t.cat([z, z.square()], -1).half().flatten(0, 1)
        w = posterior(z, mix)
        # A match is only counted once across reflected and original views.
        w = w * (1 + 0.35 * (rad.repeat(len(x)) - 1))[:, None] * 0.5
        a = x[:, slots, :64].float().flatten(0, 1)
        sq = a.square().sum(2)
        dist = (sq[:, :, None] + sq[:, None, :] - 2 * (a @ a.mT)).clamp_min(0)
        dist.diagonal(dim1=1, dim2=2).zero_()
        denom = dist.mean((1, 2), keepdim=True).clamp_min(0.00001)
        separation += w.T @ (dist / denom).flatten(1)
        grouped = w.view(len(x), -1, K)
        at_scale += grouped.sum(0).T @ scales
        exposure = grouped.sum(1)
        mass += exposure.sum(0)
        effective += exposure.square().sum(0)
        hits.index_add_(0, y, exposure)
        n += t.bincount(y, minlength=1000)
    assert n.sum() == 14880 and n.min() > 0
    m = separation / mass[:, None]
    scale = at_scale / mass[:, None]
    ess = mass.square() / effective
    # Smooth extreme ratios toward the population mean by 12 images per class.
    lift = (hits / (mass / n.sum())[None, :] + 12) / (n[:, None] + 12)
    vals, cats = lift.topk(5, dim=0)
    records = []
    for k in range(K):
        records.append(
            dict(
                id=k,
                ess=round(float(ess[k])),
                share=round(float(mass[k] / mass.sum()), 7),
                distance=[round(i, 4) for i in m[k].tolist()],
                scale=[round(i, 5) for i in scale[k].tolist()],
                associations=[
                    [int(c), round(float(v), 2), int(n[c])]
                    for c, v in zip(cats[:, k], vals[:, k])
                ],
            )
        )
    assert all(abs(sum(z["scale"]) - 1) < 0.001 for z in records)
    Path("arrangements.json").write_text(json.dumps(records, separators=(",", ":")))
    log(
        "patterns",
        len(records),
        "images",
        int(n.sum()),
        "weighted windows",
        float(mass.sum()),
    )


if __name__ == "__main__":
    main()
