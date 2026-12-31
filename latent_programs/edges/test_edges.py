"""Check signed graph cuts, unchanged source groups and all forecasts."""

import hashlib
import pickle
import unittest
from zipfile import ZipFile

import numpy as np

from contrastive import test_contrastive as primary
from contrastive.data import ROOT as PARENT
from contrastive.scale.data import ROOT as SCALE
from contrastive.test_contrastive import read
from discovery.geometry import decode
from discovery.review import SET, tasks
from distinctive.attribution import report as attribution
from elastic.mesh import DRAWS, lattice
from elastic.predict import inspect
from reach.propose import PANELS
from recurrence.render import summarize

from .data import GROUPS, METHODS, ROOT
from .fit import snapshot
from .propose import changes, conductance, decide, signed
from .score import report
from .shape import plan
from .studio import programs


class TestEdges(unittest.TestCase):
    def test_symmetric(self):
        rng = np.random.default_rng(41)
        rgb = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        raw = rng.integers(-2400, 2400, (3, 32, 32))
        old = np.zeros((32, 32), bool)
        for fixed in [old, ~old]:
            self.assertTrue((decide(fixed, raw, conductance(rgb)) == fixed).all())
        old[8:23, 8:23] = True
        result = decide(old, raw, conductance(rgb))
        transpose = decide(
            old.T.copy(),
            raw.transpose(0, 2, 1),
            conductance(rgb.transpose(1, 0, 2).copy()),
        )
        np.testing.assert_array_equal(result, transpose.transpose(0, 2, 1))
        far = abs(signed(old)) > 4
        self.assertTrue((result[:, far] == old[far]).all())
        np.testing.assert_array_equal(
            decide(old, raw, conductance(rgb), all_controls=False)[0], result[-1]
        )

    def test_replication(self):
        seen = set(SET["train"]) | {k for ids in SET["lessons"].values() for k in ids}
        n = 0
        for split in PANELS:
            with (
                np.load(ROOT / (split + ".npz")) as f,
                np.load(SCALE / (split + ".npz")) as old,
            ):
                self.assertEqual(f["methods"].tolist(), METHODS)
                self.assertFalse(seen.intersection(f["ids"]))
                seen.update(f["ids"])
                for k in ["ids", "names"]:
                    np.testing.assert_array_equal(f[k], old[k])
                masks = np.unpackbits(f["fields"], axis=-1).astype(bool)
                np.testing.assert_array_equal(f["fields"][:, 0], old["fields"][:, 0])
            rows = read(ROOT / (split + "-matches.json"))
            n += len(rows)
            result = read(ROOT / (split + "-scores.json"))
            self.assertEqual(result["events"], len(masks))
            self.assertEqual(result["missing"] + len(rows), len(masks))
            self.assertEqual(
                result["added"], (masks & ~masks[:, [0]]).sum((0, 2, 3)).tolist()
            )
            self.assertEqual(
                result["removed"], (~masks & masks[:, [0]]).sum((0, 2, 3)).tolist()
            )
            for k, v in report(rows).items():
                self.assertEqual(result[k], v)
            for before, now in zip(
                read(SCALE / (split + "-matches.json")), rows, strict=True
            ):
                self.assertEqual(before[:3], now[:3])
                self.assertEqual(before[-1][0], now[-1][0])
        self.assertEqual(n, 6881)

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
        original = changes()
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
                        a["boundary_edits"],
                        [
                            [
                                int((original[k, w] > 0).sum()),
                                int((original[k, w] < 0).sum()),
                            ]
                            for k in a["sources"]
                        ],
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
