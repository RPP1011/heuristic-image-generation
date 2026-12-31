"""Exercise released fits, anonymous fields and saved outcomes without source photos."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from affinity.fit import material
from affinity.generate import translate
from discovery.geometry import decode
from discovery.hidden import interval
from discovery.review import tasks
from recurrence.data import ROOT as PRIOR
from recurrence.render import summarize
from seams.test_seams import manual
from transport.detail import study as detail
from transport.features import GRID
from transport.match import field

from . import generate
from .bindings import study
from .bundle import pack
from .data import ALIGNED, ROOT
from .detail import report
from .evaluate_fill import summarize as filled
from .fill import infer
from .fit import snapshot
from .match import descriptor, hide, prediction, support
from .material import mix
from .null import distortions, fields, trial
from .register import match
from .render import LABELS
from .score import predictions
from .score import summarize as primary
from .studio import geometry, programs


def read(p):
    return json.loads(p.read_bytes())


class TestConstellations(unittest.TestCase):
    def test_motion(self):
        image = np.random.default_rng(27).integers(0, 256, (128, 128, 3), dtype="uint8")
        source = descriptor(image)
        for item, mirror, dx in [
            (image, False, 0),
            (image[:, ::-1].copy(), True, 0),
            (np.roll(image, 8, 1), False, 8),
        ]:
            dest = descriptor(item)
            ref = descriptor(item[:, ::-1].copy())
            flow, confidence, flip = prediction(source, dest, ref, controls=False)
            fields, check = prediction(source, dest, ref, controls=True)
            np.testing.assert_array_equal(flow, fields[-1])
            self.assertEqual(flip, mirror)
            self.assertEqual(check, flip)
            self.assertTrue((confidence >= 0).all() and (confidence <= 1).all())
            if flip:
                flow[:, :, 0] += 2 * field(GRID)[:, :, 0] - 127
            np.testing.assert_allclose(
                np.median(flow[3:-3, 3:-3], (0, 1)), [dx, 0], atol=0.1
            )

    def test_neighbors(self):
        x = np.zeros((256, 256), "f")
        x[85, 85] = 1
        y = support(x)
        self.assertLess(abs(y[85, 85]), 1e-8)
        self.assertGreater(y[86, 86], 0)
        self.assertGreater(y[86, 86], y[86, 87])
        # Index 103 is only one row and one column away on a 16-wide grid.
        self.assertGreater(y[86, 103], 0)
        self.assertEqual(y[86, 86 + 4 * 16], 0)

    def test_no_peeking(self):
        image = np.random.default_rng(822).integers(
            0, 256, (128, 128, 3), dtype="uint8"
        )
        for i in range(4):
            changed = image.copy()
            changed[:, i * 32 : (i + 1) * 32] = 73
            np.testing.assert_array_equal(hide(image, i), hide(changed, i))
        # A constant flow from textured sites should survive a missing quarter.
        left = descriptor(hide(image, 2))
        right = descriptor(image)
        z = np.zeros((16, 16, 2), "f")
        z[:] = [8, 0]
        z[:, 8:12] = [0, -32]
        out = infer(z, left, right, False)[-1]
        np.testing.assert_allclose(out[4:12, 8:12, 0], 8, atol=0.4)
        np.testing.assert_array_equal(out[:, :8], z[:, :8])

    def test_signed_bands(self):
        # Dark alternating cells should retain their mean after subtraction.
        a = np.indices((192, 192)).sum(0) % 2
        im = np.stack([a * 80 + 10] * 3, 2).astype("uint8")
        view = SimpleNamespace(rgb=im, context=im, sdf=np.full(im.shape[:2], 9, "f"))
        (x, s, _), _, c, _ = match([(view, False)] * 3)
        self.assertEqual(x.dtype, np.float32)
        ids = np.ones((48, 48), int)
        for out in [material(x, s, ids)[0], mix(x, s, ids, c)[0]]:
            self.assertAlmostEqual(float(out.mean()), 50, places=2)

    def test_landmarks(self):
        self.assertEqual(sum(1 for _ in predictions()), 5384)
        with np.load(ROOT / "distances.npz") as f:
            r = primary(**f)
        self.assertEqual(r, read(ROOT / "landmarks.json"))
        self.assertEqual(r["all"]["complete"]["landmarks"], 39244)
        self.assertEqual(r["all"]["hidden"]["landmarks"], 9814)
        self.assertEqual(r["disjoint"]["complete"]["pairs"], 5312)
        self.assertEqual(len(r["disjoint"]["hidden"]["categories"]), 18)

    def test_supplement(self):
        held = read(ROOT / "held.json")
        earlier = (
            read(ROOT / "split.json")["images"]
            + read(Path("run/transport/split.json"))["images"]
        )
        self.assertFalse(set(earlier) & set(held["images"]))
        with np.load(ROOT / "filled.npz") as f:
            self.assertEqual(f["delta"].shape, (2048, 7, 16, 16, 2))
        with np.load(ROOT / "fill-distances.npz") as f:
            r = filled(**f)
        self.assertEqual(r, read(ROOT / "completion.json"))
        self.assertEqual(r["all"]["pairs"], 2048)
        self.assertEqual(
            r["hidden"]["landmarks"] + r["visible"]["landmarks"], r["all"]["landmarks"]
        )

    def test_fits(self):
        self.assertEqual(read(ROOT / "retention.json"), snapshot())
        self.assertEqual(read(ROOT / "bindings.json"), study())
        for name, n in [("base", 379), ("lessons", 96)]:
            with (
                np.load(ROOT / (name + ".npz")) as a,
                np.load(ALIGNED / (name + ".npz")) as b,
            ):
                self.assertEqual(len(a["words"]), n)
                for key in ["words", "bindings", "contexts"]:
                    np.testing.assert_array_equal(a[key], b[key])
                np.testing.assert_array_equal(
                    a["params"][..., 7:], b["params"][..., 7:]
                )
                np.testing.assert_array_equal(
                    a["params"][..., 7] > 0, a["bindings"] > 0
                )
            f = name + "-sources.json"
            previous = read(PRIOR / f)
            for root in [ROOT, ALIGNED]:
                new = read(root / f)
                self.assertEqual(new.keys(), previous.keys())
                for word in new:
                    for a, b in zip(new[word], previous[word], strict=True):
                        self.assertEqual(a["sources"], b["sources"])
                        self.assertEqual(len(set(a["sources"])), 3)
                        self.assertEqual(a["mirror"], b["mirror"])
                        self.assertGreater(a["min_weight"], 0)
                        self.assertEqual(
                            a["turns"],
                            sum(
                                x != y
                                for x, y in zip(a["mirror"], a["facing"], strict=True)
                            ),
                        )

    def test_signal(self):
        image = np.random.default_rng(17821).integers(
            0, 256, (48, 48, 3), dtype="uint8"
        )
        ones = np.ones((48, 48), bool)
        r = detail([image] * 3, ones, [image])
        np.testing.assert_allclose(r, np.ones((3, 3)), atol=1e-6)
        values = read(ROOT / "detail.json")
        rows = values.pop("rows")
        self.assertEqual(report(rows), values)
        self.assertEqual(values["missing"], 0)
        self.assertEqual(values["poses"], 475)
        self.assertEqual(values["words"], 80)

    def test_null(self):
        mask = np.ones((192, 192), bool)
        warp = np.zeros((3, 192, 192, 2), "f")
        self.assertEqual(distortions(warp, mask), [0, 0, 0])
        warp[..., 0] = np.arange(192) * -4.0
        self.assertEqual(distortions(warp, mask)[:2], [1, 1])
        rng = np.random.default_rng(734721)
        rows = read(ROOT / "null.json")["spectra"]
        self.assertEqual(len(rows), 3)
        for j, doc in enumerate(rows):
            x = np.array(doc["rows"])
            self.assertEqual(x.shape, (32, 12))
            np.testing.assert_allclose(x[:, 6:9], x[:, 3:6] - x[:, :3])
            self.assertEqual(interval(x), doc["summary"])
            self.assertEqual(doc["exponent"], -j)
        np.testing.assert_allclose(trial(fields(rng, 0)), rows[0]["rows"][0], atol=1e-6)

    def test_manual(self):
        z = manual()
        updated = translate(z, 1, 0, 8, -6)
        self.assertEqual(z["groups"][1]["parts"][1], updated["groups"][1]["parts"][1])
        diff = np.any(decode(z) != decode(updated), axis=-1)
        self.assertTrue(diff.any() and not diff[:, 65:].any())
        a, b, c = programs("book left of bowl", 786)
        self.assertEqual(geometry(b), geometry(c))
        self.assertEqual(a["groups"][0], c["groups"][0])
        self.assertNotEqual(b, c)
        self.assertEqual(c, generate.plan("book left of bowl", 786, lessons=False))

    def test_outputs(self):
        suite = set(tasks())
        for folder in (ALIGNED, ROOT):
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
        self.assertEqual(
            summarize(read(ROOT / "geometry-rows.json"), LABELS),
            read(ROOT / "geometry.json"),
        )
        edits = read(ROOT / "edits.json")
        self.assertEqual(set(edits), suite)
        for row in edits.values():
            self.assertGreater(row["changed"], 0)
            self.assertEqual(row["outside"], 0)
        with ZipFile(ROOT / "edited.zip") as f:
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
                                "regions.npz",
                                "flow.npz",
                                "distances.npz",
                            )
                        )
                        for k in f.namelist()
                    )
                )
