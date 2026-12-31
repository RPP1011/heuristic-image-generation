"""An exact replay with independent leaders for registration and the blend."""

import json

import cv2
import numpy as np

from affinity.fit import regions
from affinity.generate import subject
from claims import generate
from claims.fit import encode, observe
from claims.paint import plan
from consensus.fusion import fuse, registered, silhouette
from contours.fit import average
from contours.generate import draw
from pigments.generate import apply

from .inverse import record
from .scene import PARENTS, ROOT, SEED, prompt, uncolored
from .support import CASES, meta
from .trace import iou


def rotate(sequence, index):
    return sequence[index:] + sequence[:index]


def order(word):
    j = meta(word)[1]["index"]
    rec = json.loads((generate.ROOT / "base-sources.json").read_bytes())[word][j]
    g = [
        (observe((uid, (word, 0))), flip)
        for uid, flip in zip(rec["sources"], rec["mirror"], strict=True)
    ]
    rows = {
        "sources": rec["sources"],
        "mirror": rec["mirror"],
        "index": j,
        "variants": {},
    }
    masks = [np.stack([v.sdf[:, :: -1 if mirror else 1] >= 0 for v, mirror in g])]
    modes = generate.vocabulary()[word]
    baseline = modes[j][0]
    core = baseline[..., 7] >= 16
    for lead in range(3):
        rgb, sdf, _ = registered(rotate(g, lead))
        masks.append(np.roll(sdf >= 0, lead, axis=0))
        for blend in range(3):
            code = str(lead) + str(blend)
            aligned = np.roll(rgb, lead - blend, axis=0)
            signed = np.roll(sdf, lead - blend, axis=0)
            alpha = silhouette(signed)
            ids = regions(aligned, alpha)
            image, _ = fuse(aligned)
            variation = np.sqrt(average((aligned - average(aligned)) ** 2).mean(2))
            state = encode(image, alpha, variation)
            if code == "00":
                np.testing.assert_array_equal(state, baseline)
                np.testing.assert_array_equal(ids, modes[j][2])
            rng = np.random.default_rng(SEED)
            _, local = draw(word, SEED, 1, modes)
            new, _, _ = subject(
                (state, None, ids),
                local,
                True,
                rng.uniform(0.95, 1.06),
                rng.normal(0, 0.43, 3),
            )
            z = uncolored(word, SEED)
            new.update({k: z["groups"][2][k] for k in PARENTS})
            z["groups"][2] = new
            apply(z, [(word, "red"), (word, "blue")])
            normal = plan(prompt(word), SEED)
            assert z["groups"][:2] == normal["groups"][:2]
            if code == "00":
                assert z == normal
            record(word + "-order-" + code, z)
            selection = state[..., 7] >= 16
            rows["variants"][code] = {
                "overlap": iou(core, selection),
                "area": int(selection.sum()),
                "regions": int(ids.max()),
            }
    print(word, rows, flush=True)
    return rows, np.stack(masks)


def run():
    cv2.setNumThreads(1)
    data = {}
    fields = {}
    for w in CASES:
        data[w], fields[w] = order(w)
    np.savez_compressed(ROOT / "anchor.npz", **fields)
    (ROOT / "anchor.json").write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    run()
