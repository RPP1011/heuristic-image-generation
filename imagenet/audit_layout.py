"""Recount saved top-five predictions with NumPy, including paired changes."""

import numpy as np
import json
from pathlib import Path


def table(a, old, limit):
    y = a["truth"]
    assert len(y) == limit and y.min() >= 0 and y.max() < 1000
    assert len(np.unique(y)) == 1000
    output = {}
    for k in a:
        if k == "truth":
            continue
        p = a[k]
        assert p.shape == (len(y), 5) and p.min() >= 0 and p.max() <= 999
        assert (np.diff(np.sort(p, axis=1), axis=1) > 0).all()
        hit = p == y[:, None]
        out = dict(counts=[int(hit[:, 0].sum()), int(hit.any(1).sum())])
        for other in old:
            otherhit = a[other][:, 0] == y
            top = hit[:, 0]
            gain = int((top & ~otherhit).sum())
            loss = int((otherhit & ~top).sum())
            diff = (gain - loss) / limit
            hw = 1.96 * (((gain + loss) / limit - diff * diff) / limit) ** 0.5
            out[other] = dict(
                gain=gain,
                loss=loss,
                net=round(diff * 100, 5),
                paired95=[round(100 * (diff - hw), 4), round(100 * (diff + hw), 4)],
            )
        output[k] = out
    return output


def audit():
    a = np.load("confirmation.npz")
    u = table(a, ["global", "local", "reversed"], 14880)
    assert {k: item["counts"] for k, item in u.items()} == json.load(
        open("confirm.json")
    )
    result = {"confirmation": u}
    rc = np.load("reduced_check.npz")
    assert np.array_equal(rc["truth"], a["truth"])
    result["reduced_confirmation"] = table(rc, ["appearance", "local"], 14880)
    if Path("validation.npz").exists():
        v = dict(np.load("validation.npz"))
        rc = np.load("reduced_eval.npz")
        assert np.array_equal(rc["truth"], v["truth"])
        v["reduced"] = rc["reduced"]
        prior = np.load("jitter_rows.npz")
        assert np.array_equal(v["truth"], prior["truth"])
        assert (np.bincount(v["truth"]) == 50).all()
        v["saved"] = prior["final"]
        result["validation"] = table(v, ["baseline", "saved", "spatial"], 50000)
        result["changed_top1"] = int(
            (v["baseline"][:, 0] != prior["final"][:, 0]).sum()
        )
        result["changed_lists"] = int((v["baseline"] != prior["final"]).any(1).sum())
        delta = np.bincount(
            v["truth"][v["spatial"][:, 0] == v["truth"]], minlength=1000
        ) - np.bincount(v["truth"][v["baseline"][:, 0] == v["truth"]], minlength=1000)
        result["better_equal_worse"] = [
            int((delta > 0).sum()),
            int((delta == 0).sum()),
            int((delta < 0).sum()),
        ]
        assert result["validation"]["saved"]["counts"] == [33104, 41815]
        y = v["truth"]
        info = {}
        for k in [1, 5]:
            old = (v["baseline"][:, :k] == y[:, None]).any(1)
            new = (v["reduced"][:, :k] == y[:, None]).any(1)
            gain = int((new & ~old).sum())
            loss = int((old & ~new).sum())
            diff = (gain - loss) / len(y)
            d = np.bincount(y[new], minlength=1000) - np.bincount(
                y[old], minlength=1000
            )
            hw = 1.96 * (((gain + loss) / len(y) - diff * diff) / len(y)) ** 0.5
            info[str(k)] = dict(
                gain=gain,
                loss=loss,
                net=round(diff * 100, 5),
                paired95=[round(100 * (diff - hw), 4), round(100 * (diff + hw), 4)],
                classes=[int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())],
            )
        result["revised_changes"] = info
    return result


if __name__ == "__main__":
    result = audit()
    for split in ["confirmation", "reduced_confirmation", "validation"]:
        if split in result:
            print(split)
            for key, row in result[split].items():
                print(
                    key,
                    *row["counts"],
                    row[
                        {
                            "confirmation": "global",
                            "reduced_confirmation": "appearance",
                            "validation": "baseline",
                        }[split]
                    ],
                )
    Path("spatial_audit.json").write_text(json.dumps(result, indent=2) + "\n")
