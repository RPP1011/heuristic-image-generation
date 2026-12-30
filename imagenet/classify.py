"""Single-image classifier and frozen validation. Run from the extracted project folder."""

from pathlib import Path
import json, sys
import torch as t
import numpy as np
from features import sizes, variants, log, encode
from photos import rectangle, decode
from discriminate import unpack
from systemfit import centered, readall
from condition import normalize
from refine import predict_scores


def load():
    head = t.load("full-head.pt", weights_only=True, map_location="cuda")
    post = t.load("full-post.pt", weights_only=True, map_location="cuda")
    post["choice"] = json.loads(Path("refined.json").read_text())["choice"]
    local = t.load("code.pt", weights_only=True, map_location="cuda")
    return head["mean"], unpack(head).half(), post, local


def decision(x, model):
    mu, w, params, _ = model
    z = centered(x, mu)
    raw = t.mm(z, w, out_dtype=t.float32)
    plain = normalize(raw / params["std"] ** params["power"])
    return plain, predict_scores(raw, params)


def predict(buf, model):
    img = rectangle(decode(buf), 480)
    rgb = t.as_tensor(img.copy(), device="cuda").unsqueeze(0)
    q = encode(rgb, model[-1], sizes, variants["mid"])
    return decision(q, model)[1][0]


def validate():
    model = load()
    fields = ["truth", "uncalibrated", "final"]
    out = {k: [] for k in fields}
    for i, data, y in readall(list(range(310, 324))):
        for x, b in zip(data.split(1024), y.split(1024)):
            plain, final = decision(x, model)
            assert final.isfinite().all()
            for k, a in zip(
                fields, [b, plain.topk(5, 1).indices, final.topk(5, 1).indices]
            ):
                out[k].append(a.cpu().numpy().astype(np.int16))
        log("validation shard", i)
    np.savez_compressed(
        "new_rows.npz", **{k: np.concatenate(v) for k, v in out.items()}
    )
    from check import counts

    results = counts()
    Path("scores.json").write_text(json.dumps(results, indent=2))
    log("validation", results)


def replay():
    from photos import read

    model = load()
    pred = np.load("new_rows.npz")["final"]
    samples = set(range(0, 3000, 250))
    check = []
    for j, raw, _ in read(310, samples):
        top = predict(raw, model).topk(5).indices.cpu().numpy()
        check.append([j, bool(top[0] == pred[j, 0]), bool(np.all(top == pred[j]))])
    log("single image replay", check)


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate()
    elif sys.argv[1] == "replay":
        replay()
    else:
        model = load()
        labels = json.load(open("labels.json"))
        for path in sys.argv[1:]:
            z = predict(Path(path).read_bytes(), model)
            print(path)
            for i in z.topk(5).indices.tolist():
                print(i, *labels[i], round(float(z[i]), 3))
