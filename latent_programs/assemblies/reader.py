"""Post hoc measurement only. This module is never imported by any generator."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

CACHE = Path("cache/assemblies")
VERSION = "6b7c523703ae26e39be4b03774966f8571c7f523"
SHA = {
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
}


def path(name):
    f = CACHE / name
    if not f.exists():
        import requests

        folder = "" if name.endswith("json") else "onnx/"
        url = f"https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/{VERSION}/{folder}{name}"
        response = requests.get(url, timeout=140)
        response.raise_for_status()
        f.write_bytes(response.content)
    if hashlib.sha256(f.read_bytes()).hexdigest() != SHA[name]:
        raise ValueError(name)
    return str(f)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def prep(image):
    a = (
        np.array(
            Image.fromarray(image).resize((224, 224), Image.Resampling.BICUBIC)
        ).astype("f")
        / 255.0
    )
    x = (a - [0.48145466, 0.4578275, 0.40821073]) / [0.26862954, 0.26130258, 0.27577711]
    return x.transpose(2, 0, 1).astype("f")


class Reader:
    def __init__(self, words):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        ort.disable_telemetry_events()
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 3
        opt.inter_op_num_threads = 1
        tokenizer = Tokenizer.from_file(path("tokenizer.json"))
        if hasattr(tokenizer, "compile"):
            tokenizer = tokenizer.compile()
        text = ort.InferenceSession(
            path("text_model_quantized.onnx"), opt, providers=["CPUExecutionProvider"]
        )
        targets = []
        for word in words:
            tokens = tokenizer.encode("a photo of a " + word).ids
            targets.append(
                text.run(None, {"input_ids": np.array([tokens], np.int64)})[0][0]
            )
        self.targets = unit(np.stack(targets))
        self.reader = ort.InferenceSession(
            path("vision_model_quantized.onnx"), opt, providers=["CPUExecutionProvider"]
        )

    def score(self, pics):
        # One image per call to avoid dynamic quantization depending on other images.
        return np.stack(
            [
                (
                    unit(self.reader.run(None, {"pixel_values": prep(img)[None]})[0])
                    @ self.targets.T
                )[0]
                for img in pics
            ]
        )


def summary(values):
    values = np.asarray(values)
    rng = np.random.default_rng(27)
    samples = values[rng.integers(len(values), size=(4000, len(values)))].mean(1)
    return [float(values.mean()), *np.quantile(samples, [0.025, 0.975]).tolist()]


def retrieval(array):
    n = array.shape[1]
    own = np.diagonal(array, axis1=1, axis2=2)
    rank = 1 + (array > own[..., None]).sum(2)
    return {
        "top1": (rank == 1).mean(0),
        "top5": (rank <= 5).mean(0),
        "pairwise": 1 - (rank - 1).mean(0) / (n - 1),
        "cosine": own.mean(0),
    }


def evaluate():
    folder = Path("run/assemblies")
    spec = json.loads((folder / "prompts.json").read_text())
    words = spec["words"]
    n = len(words)
    reader = Reader(words)
    archive = np.load(CACHE / "drawings.npz")
    scores = {}
    for method in archive:
        pics = archive[method]
        scores[method] = reader.score(pics).reshape(-1, n, n)
        print(method, len(pics), flush=True)
    pairs = np.load(CACHE / "pairs.npz")
    p = reader.score(pairs["pics"]).reshape(-1, 4, n)
    # (a left of b) vs (b left of a) by the score of the actual side crops.
    # c changes only the first term, preserving the second occurrence.
    stats = []
    for row, (i, j, k) in zip(p, pairs["ids"], strict=True):
        left, right, modified, swapped_left = row
        margin = left[i] - left[j] + right[j] - right[i]
        switch = left[i] - left[k] + modified[k] - modified[i]
        stats.append(
            [
                float(margin > 0) + 0.5 * (margin == 0),
                margin,
                float(switch > 0) + 0.5 * (switch == 0),
                switch,
                np.max(abs(right - swapped_left)),
            ]
        )
    result = {}
    metrics = {name: retrieval(v) for name, v in scores.items()}
    for name, table in metrics.items():
        result[name] = {k: summary(v) for k, v in table.items()}
    deltas = {}
    for test in ("aligned", "original"):
        deltas[test] = {
            k: {t: summary(metrics[test][t] - row[t]) for t in row}
            for k, row in metrics.items()
            if k != test
        }
    pairs_result = {
        key: summary(v)
        for key, v in zip(
            (
                "assignment",
                "assignment_margin",
                "substitution",
                "substitution_margin",
                "same_after_swap_max_error",
            ),
            np.array(stats).T,
        )
    }
    report = {
        "n": n,
        "reader": VERSION,
        "per_category": result,
        "paired_difference": deltas,
        "pairs": pairs_result,
    }
    (folder / "reader.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(folder / "scores.npz", **scores, pairs=p, pair_ids=pairs["ids"])
    print({k: round(v["pairwise"][0], 4) for k, v in result.items()}, pairs_result)


if __name__ == "__main__":
    evaluate()
