"""Recheck conclusions and replay geometry from the committed evidence only."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from affinity.generate import translate
from discovery.geometry import decode
from discovery.review import SET, tasks
from distinctive.attribution import report as source_report
from distinctive.data import ROOT as PRIOR
from distinctive.data import SPLITS
from elastic.mesh import DRAWS, lattice
from elastic.predict import inspect
from recurrence.render import summarize as geometry_report
from seams.test_seams import manual

from . import shape
from .bundle import pack
from .data import FIXED, METHODS, PANELS, ROOT
from .fit import GROUPS, snapshot
from .observe import Q
from .reference import Bank
from .render import LABELS
from .score import report
from .studio import programs


def read(path):
    return json.loads(path.read_bytes())


class TestContrastive(unittest.TestCase):
    def test_answer_never_uses_own_photo(self):
        bank = Bank.__new__(Bank)
        bank.events = {
            "w": {str(i): np.array([Q, Q * i], dtype="i4") for i in range(6)}
        }
        bank.tokens = {str(i): {"w", "v"} if i < 3 else {"w"} for i in range(6)}
        bank.totals = {"w": sum(bank.events["w"].values())}
        a, counts = bank.pools("1", "w", "v")
        self.assertEqual(counts, [5, 2, 2])
        np.testing.assert_array_equal(a[2], [3, 12])
        np.testing.assert_array_equal(a[:, 0], [5, 3, 3])
        bank.events["w"]["1"][1] += 32 * Q
        bank.totals["w"][1] += 32 * Q
        np.testing.assert_array_equal(bank.pools("1", "w", "v")[0], a)
        bank.tokens["4"].add("v")
        bank.tokens["3"].add("v")
        b, counts = bank.pools("1", "w", "v")
        self.assertEqual(counts, [5, 4, 0])
        np.testing.assert_array_equal(b[0], b[2])

    def test_counts(self):
        # Reconstruct eligibility independently from the actual spoken membership index.
        data = read(ROOT / "index.json")
        records = data["fit"]["records"] | data["lessons"]["records"]
        seen = set(records)
        self.assertEqual(set(data["fit"]["records"]), set(SET["train"]))
        self.assertEqual(len(seen), 6188)
        self.assertFalse(set(data["words"]) & set(SET["lessons"]))
        references = {}
        for uid, (names, events) in records.items():
            for w in events:
                self.assertIn(w, names)
                references.setdefault(w, set()).add(uid)
        for w, ids in SET["lessons"].items():
            self.assertEqual(references[w], set(ids))
            self.assertEqual(len(ids), 8)
        for split, n in zip(["sources", *PANELS], [3052, 3432, 3601], strict=True):
            pools = read(ROOT / (split + "-pools.json"))
            self.assertEqual(len(pools), n)
            ids = {k for k, _, _ in pools}
            if split != "sources":
                self.assertFalse(ids & seen)
                seen.update(ids)
            else:
                self.assertTrue(ids <= seen)
            for k, w, m in pools:
                v = m["rival"]
                yes = False
                for key, a, b in [("target_counts", w, v), ("rival_counts", v, w)]:
                    if a is None:
                        self.assertEqual(m[key], [0] * 3)
                        continue
                    obs = references[a] - {k}
                    mcount = sum(b in records[uid][0] for uid in obs)
                    remove = mcount if len(obs) - mcount >= 2 else 0
                    self.assertEqual(m[key], [len(obs), mcount, remove])
                    yes |= remove > 0
                self.assertEqual(m["eligible"], yes)

    def test_evaluation(self):
        for split in PANELS:
            entries = read(ROOT / (split + "-pools.json"))
            with np.load(ROOT / (split + ".npz")) as f:
                self.assertEqual(f["methods"].tolist(), METHODS)
                self.assertEqual(
                    list(zip(f["ids"], f["names"], strict=True)),
                    [(k, w) for k, w, _ in entries],
                )
                fields = f["fields"]
                heat = f["heat"]
            archive, method = SPLITS[split]
            with np.load(Path("run", split, archive + ".npz")) as f:
                data = f["fields"][:, f["methods"].tolist().index(method)]
                original = dict(
                    zip(zip(f["ids"], f["names"], strict=True), data, strict=True)
                )
            self.assertEqual(len(entries), len(original))
            for (k, w, m), a, b in zip(entries, fields, heat, strict=True):
                np.testing.assert_array_equal(original[k, w], a[0])
                if not m["eligible"]:
                    self.assertTrue((a[2:] == a[2]).all() and (b == b[0]).all())
            stored = read(ROOT / (split + "-scores.json"))
            rows = read(ROOT / (split + "-matches.json"))
            for k, v in report(rows).items():
                self.assertEqual(stored[k], v)
            self.assertEqual(stored["missing"] + len(rows), len(entries))

    def test_attribution(self):
        records = read(ROOT / "evaluation.json")
        maps = read(ROOT / "maps.json")
        out = source_report(records, maps, methods=GROUPS)
        self.assertEqual(out, read(ROOT / "attribution.json"))
        self.assertEqual(set(records), set(SET["words"]))
        old = read(PRIOR / "evaluation.json")
        for w, d in records.items():
            self.assertEqual(d["previous"], old[w]["distinctive"])
        for method in GROUPS:
            self.assertEqual(out["poses"][method]["appearances"], 379)
            self.assertEqual(out["detail"][method]["poses"], 475)

    def test_geometry(self):
        self.assertEqual(read(ROOT / "retention.json"), snapshot())
        for name, n in [("base", 379), ("lessons", 96)]:
            path = name + "-sources.json"
            old = read(PRIOR / path)
            for folder in (FIXED, ROOT):
                meta = read(folder / path)
                self.assertEqual(meta.keys(), old.keys())
                with np.load(folder / (name + ".npz")) as f:
                    words = f["words"]
                    self.assertEqual(len(words), n)
                    np.testing.assert_array_equal(
                        f["params"][..., 7] > 0, f["bindings"] > 0
                    )
                with np.load(folder / (name + "-mesh.npz")) as f:
                    np.testing.assert_array_equal(f["words"], words)
                    for nodes in f["nodes"]:
                        for mix in DRAWS:
                            self.assertGreater(inspect(lattice(nodes, mix))[1], 0)
                for w in old:
                    for now, earlier in zip(meta[w], old[w], strict=True):
                        for key in ("sources", "mirror"):
                            self.assertEqual(now[key], earlier[key])
                        self.assertEqual(len(set(now["sources"])), 3)
                        self.assertGreater(now["min_weight"], 0)
                        if name == "lessons":
                            self.assertTrue(
                                set(now["sources"]) <= set(SET["lessons"][w])
                            )

    def test_manual(self):
        z = manual()
        after = translate(z, 1, 0, 8, -6)
        self.assertEqual(z["groups"][1]["parts"][1], after["groups"][1]["parts"][1])
        diff = np.any(decode(z) != decode(after), 2)
        self.assertTrue(diff.any() and not diff[:, 65:].any())
        args = ("tree right of apple", 23)
        for fit, z in enumerate(programs(*args)):
            for i in (1, 2):
                new = shape.plan(*args, subject=i, fit=fit, mix=[0.2, 0.65, 0.15])
                self.assertFalse(np.array_equal(decode(z), decode(new)))
                for a, b in zip(
                    new["groups"][i]["parts"], z["groups"][i]["parts"], strict=True
                ):
                    a.pop("warp")
                    a.update(x=b["x"], y=b["y"])
                self.assertEqual(z, new)
        with self.assertRaises(ValueError):
            shape.plan("tree", 23, mix=[1.0, 0.0, 0.0], subject=2)

    def test_outputs(self):
        suite = set(tasks())
        for folder in (FIXED, ROOT):
            records = read(folder / "manifest.json")
            self.assertEqual(set(records), suite)
            with ZipFile(folder / "images.zip") as f:
                self.assertEqual(len(f.namelist()), 520)
                for k, row in records.items():
                    self.assertEqual(
                        hashlib.sha256(f.read(k + ".png")).hexdigest(), row["sha256"]
                    )
            rows = read(folder / "reference-results.json")
            self.assertEqual(len(rows), 32)
            self.assertTrue(all("unsupported" in row for row in rows))
        self.check_edits(suite, ROOT, LABELS)

    def check_edits(self, suite, root, labels):
        self.assertEqual(
            geometry_report(read(root / "geometry-rows.json"), labels),
            read(root / "geometry.json"),
        )
        edits = read(root / "edits.json")
        self.assertEqual(set(edits), suite)
        for row in edits.values():
            self.assertGreater(row["changed"], 0)
            self.assertEqual(row["outside"], 0)
        with ZipFile(root / "edited.zip") as f:
            self.assertEqual(set(f.namelist()), {k + ".png" for k in suite})
            self.assertIsNone(f.testzip())

    def test_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "archive.zip"
            pack(p)
            with ZipFile(p) as f:
                self.assertIsNone(f.testzip())
                self.assertFalse(
                    any(
                        k.endswith(
                            (
                                ".jpg",
                                ".png",
                                ".zip",
                                "outcomes.npz",
                                "lvis.npz",
                                "predictions.npz",
                                "sources.npz",
                                "index.json",
                                "recurrence.npz",
                                "coherence.npz",
                                "lessons-evidence.npz",
                                "/fit.npz",
                                "proposals.npz",
                            )
                        )
                        for k in f.namelist()
                    )
                )
