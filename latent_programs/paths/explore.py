"""Export exact mixing coefficients and displacement fields to an offline inspector."""

import json
import zlib
from base64 import b64encode
from pathlib import Path

import numpy as np

from consensus.weights import tiles

from .bands import read_poses
from .data import CACHE, ROOT
from .shape import MODELS


def pack(*arrays):
    raw = b"".join(a.tobytes() for a in arrays)
    return b64encode(zlib.compress(raw, 5)).decode()


def panels():
    data = {}
    banks = {
        key: model.vocabulary()
        for key, model in zip(("previous", "paths"), MODELS[::2], strict=True)
    }
    for key, w, i, inside, core, hits, known, coeff, uids in read_poses():
        poses = data.setdefault(w, {}).setdefault(key, [])
        assert len(poses) == i
        # Zero marks unused sites. The first three bits record target hits.
        flags = np.zeros(inside.shape, "u1")
        flags[inside] = 16 + 8 * core + np.array([1, 2, 4]) @ hits
        rgb = np.rint(tiles(banks[key][w][i][0])[inside]).astype("u1")
        assert (coeff[0] == coeff[0, :, :1]).all()
        poses.append(
            {
                "ids": uids,
                "known": known,
                "low": coeff[0, :, 0].tolist(),
                "means": coeff.mean(2).tolist(),
                "n": int(inside.sum()),
                "blob": pack(flags, rgb, coeff[1:, :2].astype("<u2")),
            }
        )
    return data


def motion():
    out = {}
    for name in ["clips", "spair"]:
        with (
            np.load(ROOT / (name + ".npz")) as f,
            np.load(ROOT / (name + "-gaps.npz")) as g,
        ):
            assert f["scale"] == g["scale"] == 64
            d = f["delta"][:, -1]
            extra = g["delta"]
            flip = f["mirror"].tolist()
            assert str(f["methods"][-1]) == "paths"
            assert g["methods"].tolist() == ["spread", "permuted", "shrunk", "free"]
            out[name] = [
                {"flip": m, "blob": pack(np.stack([a, *b]).astype("<i2"))}
                for m, a, b in zip(flip, d, extra, strict=True)
            ]
    return out


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    content = {"terms": panels(), "moves": motion()}
    template = Path(__file__).with_name("explore.html").read_text()

    def save(path):
        raw = json.dumps(content, separators=(",", ":"))
        path.write_text(template.replace("PAYLOAD_HERE", raw))
        print(path, path.stat().st_size, flush=True)

    save(CACHE / "explore.html")
    content["terms"] = {w: content["terms"][w] for w in sorted(content["terms"])[:4]}
    content["moves"] = {k: v[:8] for k, v in content["moves"].items()}
    save(ROOT / "explore.html")


if __name__ == "__main__":
    main()
