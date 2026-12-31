"""Replay the acquisition, gestures, edits and frozen appearance suite."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from discovery.geometry import decode
from discovery.review import SET
from distinctive.data import ROOT as PRIOR
from distinctive.generate import plan as old

from .bundle import pack
from .data import PANELS, ROOT, WORDS
from .generate import plan, strip, swatches
from .observe import NOUNS
from .palette import swatches as estimate
from .render import compare
from .score import comparisons, summary
from .select import generate as select
from .select import score
from .serve import editor
from .studio import bent
from .suite import trials


def read(p):
    return json.loads(p.read_bytes())


class TestPigments(unittest.TestCase):
    def test_conditional(self):
        with np.load(ROOT / "fit.npz") as f:
            self.assertEqual(set(f["all_ids"]), set(SET["train"]))
            self.assertEqual(f["nouns"].tolist(), NOUNS)
            terms, colors, reject = f["terms"], f["hist"], f["noun_present"]
            self.assertEqual(len(terms), len(set(zip(f["ids"], terms, strict=True))))
            self.assertEqual(len(set(f["ids"])), 2036)
        with np.load(ROOT / "lookup.npz") as prior:
            rgb, v = estimate(colors, terms)
            np.testing.assert_array_equal(rgb, prior["rgb"])
            np.testing.assert_array_equal(v, prior["vote"])
        missing = []
        for noun, col in zip(NOUNS, reject.T, strict=True):
            rgb, v = estimate(colors[~col], terms[~col])
            np.testing.assert_array_equal(select.tables()[noun], v)
            for j, term in enumerate(WORDS):
                n = int(np.sum((terms == j) & ~col))
                self.assertEqual(
                    swatches()[noun][term],
                    {"count": n, "rgb": rgb[j].tolist() if n else None},
                )
                if not n:
                    missing.append((term, noun))
        self.assertEqual(missing, [("orange", "orange")])

    def test_assignments(self):
        seen = set(SET["train"]) | {k for ids in SET["lessons"].values() for k in ids}
        with np.load(ROOT / "lookup.npz") as f:
            votes = f["vote"]
        total = 0
        for split in PANELS:
            with np.load(ROOT / (split + ".npz")) as f:
                self.assertFalse(seen.intersection(f["all_ids"]))
                seen.update(f["all_ids"])
                rows, n = comparisons(
                    f["ids"], f["terms"], f["timing"], f["hist"], votes
                )
            self.assertEqual(rows, read(ROOT / (split + "-matches.json")))
            total += len(rows)
            result = read(ROOT / (split + "-scores.json"))
            self.assertEqual(result["candidates"], n)
            for k, v in summary(rows).items():
                self.assertEqual(result[k], v)
            with np.load(select.ROOT / (split + ".npz")) as f:
                rep = score.characterize(f["ids"], f["terms"], f["xy"], f["rgb"], votes)
            self.assertEqual(len(rep), 2 * len(rows))
            self.assertEqual(rep, read(select.ROOT / (split + "-matches.json")))
            for (k, a, b, _), forward, reverse in zip(
                rows, rep[::2], rep[1::2], strict=True
            ):
                self.assertEqual([k, [a, b]], forward[:2])
                self.assertEqual([k, [b, a]], reverse[:2])
            tested = read(select.ROOT / (split + "-scores.json"))
            for h in [False, True]:
                self.assertEqual(
                    score.summary(rep, h), tested["closer" if h else "all"]
                )
        self.assertEqual(total, 2333)

    def test_unmodified(self):
        self.assertEqual(strip("orange"), ("orange", [("orange", None)]))
        self.assertEqual(strip("a gray orange"), ("orange", [("orange", "grey")]))
        self.assertEqual(
            strip("the red cat to the left of a blue cat"),
            ("cat left cat", [("cat", "red"), ("cat", "blue")]),
        )
        for invalid in [
            "unknown",
            "red red tree",
            "cat above",
            "dark purple apple",
            "red horse near empty",
        ]:
            with self.assertRaises(ValueError):
                strip(invalid)
        with self.assertRaises(ValueError):
            strip("green bridge", False)
        with self.assertWarns(UserWarning):
            self.assertEqual(plan("orange orange", 1049), old("orange", 1049))
        self.assertEqual(plan("apple", 1049, False), old("apple", 1049))
        self.assertEqual(
            read(ROOT / "preserved.json"),
            {k: v["sha256"] for k, v in read(PRIOR / "manifest.json").items()},
        )
        self.assertEqual(len(read(ROOT / "preserved.json")), 520)

    def test_manual(self):
        text = "a red boat left of a blue cat"
        z = plan(text, 23)
        other = bent(text, 23, 2, [0.2, 0.65, 0.15])
        self.assertEqual(other["groups"][:2], z["groups"][:2])
        self.assertFalse(np.array_equal(decode(z), decode(other)))
        for a, b in zip(
            other["groups"][2]["parts"], z["groups"][2]["parts"], strict=True
        ):
            self.assertEqual(a["rgb"], b["rgb"])
        base = old("boat left cat", 23)
        pointed = select.plan(text, 23, cell=14)
        self.assertEqual(pointed["groups"][2], select.plan(text, 23)["groups"][2])
        self.assertEqual(pointed["groups"][0], base["groups"][0])
        self.assertGreater(compare(pointed, base)[0][0][0], 0)
        self.assertNotEqual(pointed["groups"][1], select.plan(text, 23)["groups"][1])
        with self.assertRaises(ValueError):
            select.plan(text, 23, cell=0)
        with self.assertRaises(ValueError):
            select.plan(text, 23, cell=99999)
        self.assertNotEqual(z, plan(text, 23, whole=True))

    def test_archives(self):
        suite = trials()
        self.assertEqual(suite, read(ROOT / "suite.json"))
        refs = read(ROOT / "reference-results.json")
        self.assertEqual(len(refs), 32)
        self.assertTrue(all("unsupported" in r for r in refs))
        for folder in [ROOT, select.ROOT]:
            rows = read(folder / "manifest.json")
            self.assertEqual(set(rows), set(suite))
            self.assertEqual([k for k, v in rows.items() if v["unsupported"]], ["c076"])
            self.assertEqual(rows["c076"]["pixels"], 0)
            with ZipFile(folder / "images.zip") as arc:
                self.assertEqual(len(arc.namelist()), 560)
                for k, v in rows.items():
                    self.assertEqual(
                        hashlib.sha256(arc.read(k + ".png")).hexdigest(), v["sha256"]
                    )
                    self.assertEqual(suite[k][2], v["prior"])
                    if int(k[1:]) < 160:
                        self.assertEqual(v["outside"], 0)
                    else:
                        i = int(k[1:]) - 160
                        self.assertEqual(
                            v["sans_xy"], rows[f"c{160 + (i ^ 2):03d}"]["sans_xy"]
                        )

    def test_page(self):
        for p, s in [
            ("cat", "-3"),
            ("cat", "4294967296"),
            ("cat<script>", "34"),
            ("cat touching boat", "34"),
        ]:
            with self.assertRaises(ValueError):
                editor(p, s)
        html = editor("a blue apple above a red boat", "23")
        self.assertIn('name="prompt"', html)
        self.assertIn("a blue apple above a red boat", html)
        self.assertIn('id="paintLab"', html)
        self.assertIn('id="bend"', html)

    def test_self_contained(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "drawing.zip"
            pack(p)
            with ZipFile(p) as arc:
                self.assertIsNone(arc.testzip())
                for k in arc.namelist():
                    self.assertFalse(
                        k.endswith(
                            (
                                ".png",
                                ".jpg",
                                "/sources.npz",
                                "/evaluation.json",
                                "/index.json",
                                "/fit.npz",
                                "/extent.npz",
                                "/maps.json",
                            )
                        )
                    )
