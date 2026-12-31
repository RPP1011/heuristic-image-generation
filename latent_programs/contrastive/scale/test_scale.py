"""Check the area switch, replicated panels, resulting programs and all image archives."""

import hashlib
import pickle
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from contrastive import test_contrastive as primary
from contrastive.test_contrastive import read
from discovery.geometry import decode
from discovery.review import SET, tasks
from distinctive.attribution import report as attribution
from elastic.mesh import DRAWS, lattice
from elastic.predict import inspect
from recurrence.render import summarize

from .bundle import pack
from .data import GROUPS, METHODS, PANELS, PARENT, ROOT
from .fit import snapshot
from .propose import controls, stored
from .score import report
from .shape import plan
from .studio import programs


class TestScale(unittest.TestCase):
    def test_cutoff(self):
        fraction = [0, 1 / 16, 0.25, 1]
        old = np.zeros((4, 32, 4), dtype=np.uint8)
        old[1, :2] = 255
        new = old ^ 255
        candidates = controls(range(4), ["x"] * 4, fraction, old, new)
        flags = (candidates != old[:, None]).any((2, 3))
        np.testing.assert_array_equal(flags.sum(0), [0, 4, 3, 1, 1])
        np.testing.assert_array_equal(flags[:, 4], [1, 0, 0, 0])
        np.testing.assert_array_equal(flags[:, 2], [1, 0, 1, 1])

    def test_replication(self):
        seen = set(SET["train"]) | {k for ids in SET["lessons"].values() for k in ids}
        for split in PANELS:
            with np.load(ROOT / (split + ".npz")) as f:
                self.assertEqual(f["methods"].tolist(), METHODS)
                ids, words, area, pred = [
                    f[k] for k in ("ids", "names", "area", "fields")
                ]
                self.assertFalse(seen.intersection(ids))
                seen.update(ids)
                self.assertTrue(np.isfinite(area).all())
                np.testing.assert_array_equal(
                    pred, controls(ids, words, area, pred[:, 0], pred[:, 1])
                )
            if split != "extent":
                with np.load(PARENT / (split + ".npz")) as old:
                    np.testing.assert_array_equal(old["ids"], ids)
                    np.testing.assert_array_equal(old["names"], words)
                    np.testing.assert_array_equal(old["fields"][:, :2], pred[:, :2])
            else:
                with np.load(ROOT.parent.parent / "extent" / "proposals.npz") as old:
                    np.testing.assert_array_equal(old["ids"], ids)
                    np.testing.assert_array_equal(old["names"], words)
                    np.testing.assert_array_equal(
                        old["fields"][:, old["methods"].tolist().index("structure")],
                        pred[:, 0],
                    )
            rows = read(ROOT / (split + "-matches.json"))
            result = read(ROOT / (split + "-scores.json"))
            self.assertEqual(result["events"], len(ids))
            self.assertEqual(result["missing"] + len(rows), len(ids))
            self.assertEqual(result["activated"], int((area < 1 / 16).sum()))
            for k, v in report(rows).items():
                self.assertEqual(result[k], v)
            flags = dict(zip(zip(ids, words, strict=True), area < 1 / 16, strict=True))
            for uid, w, _, active, scores in rows:
                self.assertEqual(flags[uid, w], active)
                self.assertEqual(scores[-1], scores[int(active)])

    def test_material(self):
        records = read(ROOT / "evaluation.json")
        old = read(PARENT / "evaluation.json")
        maps = read(ROOT / "maps.json")
        result = attribution(records, maps, methods=GROUPS)
        self.assertEqual(read(ROOT / "attribution.json"), result)
        self.assertEqual(set(records), set(SET["words"]))
        for w, row in records.items():
            for method in GROUPS[:2]:
                self.assertEqual(row[method], old[w][method])
        for method in GROUPS:
            self.assertEqual(result["detail"][method]["poses"], 475)
            self.assertEqual(result["poses"][method]["appearances"], 379)

    def test_same_observations(self):
        self.assertEqual(snapshot(), read(ROOT / "retention.json"))
        original = stored()
        self.assertEqual(len(original), 3052)
        for phase in ("base", "lessons"):
            name = phase + "-sources.json"
            prior = read(PARENT / name)
            current = read(ROOT / name)
            self.assertEqual(set(current), set(prior))
            for w, poses in current.items():
                for a, b in zip(poses, prior[w], strict=True):
                    for key in ("sources", "mirror"):
                        self.assertEqual(a[key], b[key])
                    self.assertEqual(
                        a["gesture_area"], [original[k, w][0] for k in a["sources"]]
                    )
                    self.assertGreater(a["min_weight"], 0)
            with np.load(ROOT / (phase + ".npz")) as f:
                words = f["words"]
                np.testing.assert_array_equal(
                    f["params"][..., 7] > 0, f["bindings"] > 0
                )
            with np.load(ROOT / (phase + "-mesh.npz")) as f:
                np.testing.assert_array_equal(f["words"], words)
                for nodes in f["nodes"]:
                    for mix in DRAWS:
                        self.assertGreater(inspect(lattice(nodes, mix))[1], 0)

    def test_manual(self):
        args = ("tree right of apple", 23)
        for i, z in enumerate(pickle.loads(pickle.dumps(programs))(*args)):
            bent = plan(*args, subject=2, fit=i, mix=[0.2, 0.65, 0.15])
            self.assertFalse(np.array_equal(decode(z), decode(bent)))
            self.assertEqual(z["groups"][:2], bent["groups"][:2])
            for a, b in zip(
                bent["groups"][2]["parts"], z["groups"][2]["parts"], strict=True
            ):
                a.pop("warp")
                a.update(x=b["x"], y=b["y"])
            self.assertEqual(z, bent)

    def test_archives(self):
        suite = set(tasks())
        manifest = read(ROOT / "manifest.json")
        self.assertEqual(set(manifest), suite)
        with ZipFile(ROOT / "images.zip") as archive:
            self.assertEqual(len(archive.namelist()), 520)
            for k, d in manifest.items():
                self.assertEqual(
                    hashlib.sha256(archive.read(k + ".png")).hexdigest(), d["sha256"]
                )
        rows = read(ROOT / "reference-results.json")
        self.assertEqual(len(rows), 32)
        self.assertTrue(all("unsupported" in r for r in rows))
        self.assertEqual(
            summarize(read(ROOT / "geometry-rows.json"), GROUPS)["preserved_reversals"],
            100,
        )
        primary.TestContrastive.check_edits(self, suite, ROOT, GROUPS)

    def test_offline(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "drawing.zip"
            pack(p)
            with ZipFile(p) as archive:
                self.assertIsNone(archive.testzip())
                for name in archive.namelist():
                    self.assertFalse(
                        name.endswith(
                            (
                                ".png",
                                ".jpg",
                                "/sources.npz",
                                "/evaluation.json",
                                "/index.json",
                                "/extent.npz",
                                "/maps.json",
                            )
                        )
                    )
