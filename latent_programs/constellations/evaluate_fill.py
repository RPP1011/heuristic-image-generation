"""Use landmarks exclusively to score the held horizontal-stripe predictions."""

import hashlib
import json
import tarfile

import numpy as np

from transport.data import archive
from transport.score import errors

from .data import ROOT
from .fill import METHODS
from .held import rank
from .score import result


def annotations():
    doc = json.loads((ROOT / "held.json").read_bytes())
    keys = set(doc["selection"])
    chosen = {}
    with tarfile.open(archive(), "r|gz") as stream:
        for item in stream:
            if not item.isfile():
                continue
            if item.name == "SPair-71k/Layout/large/trn.txt":
                assert (
                    hashlib.sha256(stream.extractfile(item).read()).hexdigest()
                    == doc["layout"]
                )
            elif item.name.startswith(
                "SPair-71k/PairAnnotation/trn/"
            ) and item.name.endswith(".json"):
                name = item.name.split("/")[-1][:-5]
                key = rank(name).hex()
                if key in keys:
                    chosen[key] = (name, json.loads(stream.extractfile(item).read()))
    assert len(chosen) == 2048
    for k in doc["selection"]:
        yield chosen[k]


def summarize(names, counts, distance, hidden):
    index = np.repeat(np.arange(len(counts)), counts)
    out = {}
    for task, mask in [
        ("hidden", hidden),
        ("visible", ~hidden),
        ("all", np.ones_like(hidden)),
    ]:
        valid = np.bincount(index[mask], minlength=len(counts))
        used = valid > 0
        doc = result(names[used], valid[used], distance[:, mask], methods=METHODS)
        for k in ("orientation", "geometry", "transfer"):
            del doc[k]
        doc["empty_pairs"] = int((~used).sum())
        doc["empty_categories"] = sorted(
            {n.split(":")[-1] for n in names} - doc["categories"].keys()
        )
        out[task] = doc
    out["recovery"] = all(d[1][1] > 0 for d in out["hidden"]["paired_delta"][:-1])
    out["retention"] = out["visible"]["paired_delta"][3][1][1] > -0.005
    return out


def run():
    names = []
    values = []
    masked = []
    with np.load(ROOT / "filled.npz") as f:
        assert f["methods"].tolist() == METHODS
        fields = f["delta"].astype("f") / f["scale"].item()
    for i, ((name, row), flow) in enumerate(zip(annotations(), fields, strict=True)):
        names.append(name)
        values.append(errors(row, flow))
        y = (np.asarray(row["src_kps"])[:, 1] + 0.5) / row["src_imsize"][1]
        masked.append(np.floor(y * 4) == i % 4)
    data = {
        "names": np.array(names),
        "counts": np.array(list(map(len, masked))),
        "distance": np.concatenate(values, axis=1),
        "hidden": np.concatenate(masked),
    }
    np.savez_compressed(ROOT / "fill-distances.npz", **data)
    out = summarize(**data)
    (ROOT / "completion.json").write_text(json.dumps(out, indent=1) + "\n")
    for k in ("hidden", "visible", "all"):
        r = out[k]
        print(
            k,
            r["pairs"],
            r["landmarks"],
            len(r["categories"]),
            np.array(r["mean"])[:, 1, 0].round(5),
        )
        print(np.array(r["paired_delta"])[:, 1].round(5))
    print(out["recovery"], out["retention"])


if __name__ == "__main__":
    run()
