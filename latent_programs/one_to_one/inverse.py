"""One-image inverse test of the released codebook. No model fitting."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from codec import encode
from confluence.code import book, decode

OUT = Path("run/one_to_one")
PDF = Path("cache/discovery/dreamlite.pdf")
JPEG_HASH = "127ccaca24cba38e2b21dd8b0ee6cb60cc563482a6bf86c333ff01ac269f69a3"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source():
    import fitz

    with fitz.open(PDF) as doc:
        page = doc[6]
        entries = sorted(
            page.get_image_info(xrefs=True),
            key=lambda r: (round(r["bbox"][1]), r["bbox"][0]),
        )
        assert len(entries) == 8 * 9
        item = entries[5 * 9 + 8]
        assert item["xref"] == 1172 and item["width"] == item["height"] == 545
        data = doc.extract_image(item["xref"])["image"]
    assert hashlib.sha256(data).hexdigest() == JPEG_HASH
    from io import BytesIO

    full = Image.open(BytesIO(data)).convert("RGB")
    return np.asarray(full.resize((256, 256), Image.Resampling.LANCZOS))


def tiles(x):
    # 4096 x 3 x 16 in decoder order
    return x.reshape(64, 4, 64, 4, 3).transpose(0, 2, 4, 1, 3).reshape(4096, 3, 16)


def catalogue():
    """Use the actual decoder to collect every possible 4x4 channel."""
    z = np.zeros((4096, 5), dtype="u1")
    z[:, 3] = np.arange(4096) // 16
    z[:, 4] = np.arange(4096) % 16
    shapes = []
    for start in range(0, 32, 3):
        z[:, :3] = np.minimum(np.arange(start, start + 3), 31)
        shapes.append(tiles(decode({"tokens": z.reshape(64, 64, 5).tolist()})))
    return np.ascontiguousarray(np.concatenate(shapes, axis=1)[:, :32])


def fit(x, table, batch=48):
    """Globally minimize RGB squared error, including clipping and rounding."""
    target = tiles(x).astype("f")
    values = table.reshape(-1, 16).astype("f")
    norm = np.square(values).sum(1)
    # All entries are exact integers. Even a three-channel squared distance
    # is <= 3*16*255**2 < 2**24. float32 therefore retains every tie.
    result = np.empty((4096, 5), dtype="u1")
    optimum = np.empty(4096, dtype="i8")
    for a in range(0, 4096, batch):
        chunk = target[a : a + batch]
        flat = chunk.reshape(-1, 16)
        cost = flat @ values.T
        cost *= -2
        cost += norm
        cost += np.square(flat).sum(1, keepdims=True)
        cost = cost.reshape(len(chunk), 3, 4096, 32)
        # Channels share a shape and gain. For a fixed pair they are independent.
        joint = cost.min(3).sum(1)
        best = joint.argmin(1)
        index = np.arange(len(chunk))
        rgb = cost[index, :, best, :].argmin(2)
        result[a : a + batch] = np.column_stack((rgb, best // 16, best % 16))
        optimum[a : a + batch] = joint[index, best]
    return {"tokens": result.reshape(64, 64, 5).tolist()}, optimum


def metrics(x, y):
    delta = np.abs(x.astype(float) - y)
    mse = np.mean(delta**2)
    return {
        "mae": float(delta.mean()),
        "rmse": float(np.sqrt(mse)),
        "psnr_db": float(10 * np.log10(255**2 / mse)),
        "within_8": float((delta.max(2) <= 8).mean()),
        "p95": float(np.percentile(delta, 95)),
    }


def save(name, z):
    path = OUT / (name + ".json")
    path.write_text(json.dumps(z, separators=(",", ":")) + "\n")
    y = decode(json.loads(path.read_text()))
    Image.fromarray(y).save(OUT / (name + ".png"))
    return y


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    x = source()
    Image.fromarray(x).save(OUT / "reference.png")
    ordinary = {"tokens": encode(x[None], book())[0].tolist()}
    before = save("projection", ordinary)
    z, err = fit(x, catalogue())
    y = save("state", z)
    np.testing.assert_array_equal(
        np.square(tiles(y).astype("i8") - tiles(x)).sum((1, 2)), err
    )
    prior = np.square(tiles(before).astype("i8") - tiles(x)).sum((1, 2))
    assert (err <= prior).all()
    report = {
        "source": "https://arxiv.org/pdf/2612.12225#page=7",
        "figure": 3,
        "row": 6,
        "column": 9,
        "pdf_jpeg": JPEG_HASH,
        "pdf_sha256": digest(PDF),
        "target": "545 x 545 full frame downsampled once via Lanczos to 256 x 256",
        "projection": metrics(x, before),
        "exact": metrics(x, y),
        "cells_improved": int((err < prior).sum()),
        "squared_error": int(err.sum()),
        "decoder_inputs": {
            name: digest(Path(name))
            for name in ("codec.py", "confluence/code.py", "run/book.npy")
        },
        "output_sha256": digest(OUT / "state.png"),
        "state_sha256": digest(OUT / "state.json"),
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["projection"], report["exact"], report["cells_improved"])


if __name__ == "__main__":
    run()
