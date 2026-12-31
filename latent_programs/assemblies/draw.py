"""Generate the complete fixed prompt suite independently of reader scores."""

import hashlib
import json
from collections import defaultdict
from copy import deepcopy

import numpy as np

from concepts.decode import decode as old
from concepts.model import Learner
from knowledge.grounding import masks
from knowledge.render import decoder

from .data import STORE
from .generate import codes, decode, plan, weights
from .motion import CACHE
from .relations import ROOT, dictionary


def scramble(z, seed):
    rows = z["groups"][0]["nodes"]
    arr = np.array(rows)
    arr[:, 2:] = arr[np.random.default_rng(seed).permutation(len(rows)), 2:]
    rows[:] = arr.tolist()


def control(words):
    # Positive control. Masks are used only to find two large validation
    # examples per class. Never feed this information to a text generator.
    from pathlib import Path

    from concepts.index import photos
    from knowledge.fetch import digest

    grids = photos(True, {"book": digest(Path("run/book.npy"))})
    items = defaultdict(list)
    for i, w, mask in masks(set(map(int, grids)), "val"):
        if w in words:
            center = np.rint(np.argwhere(mask).mean(0)).astype(int).clip(12, 20)
            items[w].append((int(mask.sum()), i, center))
    picks = {k: sorted(v, key=lambda r: -r[0])[:2] for k, v in items.items()}
    for j in range(2):
        for w in words:
            _, i, (y, x) = picks[w][j]
            crop = grids[str(i)][y - 12 : y + 12, x - 12 : x + 12]
            nodes = codes(crop[:, :, :3].astype("f"), weights()[2], dictionary())
            z = {
                "groups": [{"center": [24, 24], "size": 48, "nodes": nodes}],
                "background": [20] * 3,
                "shared": {},
            }
            yield i, decode(z), decoder().decode(crop)


def combinations(words):
    support = defaultdict(set)
    for k in ("fit", "revision"):
        d = np.load(STORE / (k + ".npz"))
        for u, w in zip(d["source"], d["word"]):
            if w in words:
                support[w].add(u)
    rng = np.random.default_rng(312)
    # Disjoint noun pairs. Prefer training non-cooccurrences. Fully
    # disclose any cases in which both terms appeared in one narration.
    pool = list(rng.permutation(len(words)).tolist())
    while pool:
        i = pool.pop()
        j = min(pool, key=lambda k: len(support[words[i]] & support[words[k]]))
        pool.remove(j)
        k = int(rng.choice([z for z in range(len(words)) if z not in (i, j)]))
        yield i, j, k, len(support[words[i]] & support[words[j]])


def paired(words):
    ids = []
    pics = []
    rows = []
    for h, (i, j, k, count) in enumerate(combinations(words)):
        a, b, c = (words[t] for t in (i, j, k))
        rel, swap = ("left of", "right of") if h % 2 == 0 else ("above", "below")
        prompts = [f"{a} {rel} {b}", f"{a} {swap} {b}", f"{c} {rel} {b}"]
        base, rev, mod = [decode(plan(q, 23, aligned=True)) for q in prompts]

        def crops(x, h=h):
            if h % 2:
                return x[:96, 48:144], x[96:, 48:144]
            return x[48:144, :96], x[48:144, 96:]

        left, right = crops(base)
        first, second = crops(rev)
        third, unchanged = crops(mod)
        assert np.array_equal(left, second) and np.array_equal(right, first)
        assert np.array_equal(right, unchanged) and not np.array_equal(left, third)
        ids.append([i, j, k])
        pics.extend([left, right, third, first])
        rows.append(
            {
                "prompts": prompts,
                "train_shared_sources": count,
                "mean_absolute_noun_change": float(
                    abs(left.astype(float) - third).mean()
                ),
            }
        )
    np.savez(CACHE / "pairs.npz", pics=pics, ids=ids)
    return rows


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    model = Learner()
    labels = sorted(
        json.loads((ROOT.parent / "concepts" / "masks.json").read_text())["all"][
            "categories"
        ]
    )
    words = [w for w in labels if w in weights()[0] and model.evidence(w, "revised")[0]]
    seeds = [23, 71]
    images = defaultdict(list)
    for seed in seeds:
        for w in words:
            images["prior_decode"].append(decoder().decode(old(model, w, seed)))
            images["original"].append(decode(plan(w, seed)))
            z = plan(w, seed, aligned=True)
            images["aligned"].append(decode(z))
            images["unlinked"].append(decode(plan(w, seed, aligned=True, linked=False)))
            blank = deepcopy(z)
            for row in blank["groups"][0]["nodes"]:
                row[6:] = [0, 0, 0]
            images["mean_only"].append(decode(blank))
            scramble(z, seed)
            images["scrambled"].append(decode(z))
    ids = []
    for i, recon, rgb in control(words):
        images["reencoded"].append(recon)
        images["observed"].append(rgb)
        ids.append(i)
    rows = paired(words)
    np.savez(CACHE / "drawings.npz", **images)
    meta = {
        "words": words,
        "seeds": seeds,
        "unsupported": sorted(set(labels) - set(words)),
        "eval_image_ids": ids,
        "pairs": rows,
        "sha256": {
            k: hashlib.sha256(np.stack(v).tobytes()).hexdigest()
            for k, v in images.items()
        },
    }
    (ROOT / "prompts.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        len(words),
        len(rows),
        "pairs",
        sum(r["train_shared_sources"] == 0 for r in rows),
        "novel",
        flush=True,
    )


if __name__ == "__main__":
    main()
