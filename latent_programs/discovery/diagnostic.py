"""Post-freeze CLIP diagnostic for single nouns only. Never used to sample."""

import io
import json
import zipfile

import numpy as np
from PIL import Image

from assemblies.generate import decode as old_decode
from assemblies.generate import plan as old_plan
from assemblies.reader import VERSION, Reader, retrieval, summary

from .corpus import OUT


def measure():
    items = json.loads((OUT / "key.json").read_text())
    spec = json.loads((OUT / "challenge.json").read_text())
    keys = {(tuple(o["terms"]), o["seed"]): k for k, o in items.items()}
    results = {"version": VERSION, "human": False}
    scores = {}
    with zipfile.ZipFile(OUT / "images.zip") as archive:
        for group, words in [("base", spec["words"]), ("novel", list(spec["lessons"]))]:
            inputs = [(w, s) for s in spec["seeds"] for w in words]
            reader = Reader(words)
            images = [
                np.array(Image.open(io.BytesIO(archive.read(keys[(w,), s] + ".png"))))
                for w, s in inputs
            ]
            raw = reader.score(images).reshape(
                len(spec["seeds"]), len(words), len(words)
            )
            metrics = retrieval(raw)
            scores[group] = raw
            results[group] = {k: summary(v) for k, v in metrics.items()}
            print(group, results[group]["top1"], flush=True)
            if group == "base":
                control = [old_decode(old_plan(w, s, aligned=True)) for w, s in inputs]
                prior = reader.score(control).reshape(raw.shape)
                scores["previous"] = prior
                old = retrieval(prior)
                results["previous"] = {k: summary(v) for k, v in old.items()}
                results["difference"] = {
                    k: summary(v - old[k]) for k, v in metrics.items()
                }
    np.savez_compressed(OUT / "reader.npz", **scores)
    (OUT / "diagnostic.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    measure()
