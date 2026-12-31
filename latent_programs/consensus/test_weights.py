"""Validate the weight interventions using only the archived data."""

import json
import unittest
from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from discovery.geometry import decode
from discovery.review import SET, tasks
from recurrence.response import unpointed

from . import activation, filters, intervene, signal, votes
from .data import PANELS, ROOT
from .generate import plan
from .video import draw
from .weights import tiles


def read(name):
    return json.loads((ROOT / (name + ".json")).read_bytes())


class TestWeights(unittest.TestCase):
    def test_directions(self):
        x = np.random.default_rng(422).normal(size=(3, 2, 96)).astype("f")
        with np.load(ROOT / "filters.npz") as f:
            self.assertEqual(set(f["words"]), set(SET["words"]) | set(SET["lessons"]))
            for w, beta in zip(f["words"], f["betas"], strict=True):
                phase = "fit" if w in SET["words"] else "lessons"
                np.testing.assert_array_equal(beta, filters.parameters(w, phase))
                np.testing.assert_allclose(
                    x @ beta[:3].T, unpointed(x, w, phase), atol=2e-5
                )
                np.testing.assert_allclose(beta[3], beta[2] - beta[0])
                for j in range(3):
                    np.testing.assert_array_equal(
                        beta[j + 4], beta[2] * (filters.CHANNELS != j)
                    )

    def test_activation(self):
        for p in PANELS:
            records = read(p + "-activations")
            self.assertEqual(activation.summarize(records), read(p + "-filters"))
            self.assertEqual(
                [(uid, w) for uid, w, *_ in records],
                [(uid, w) for uid, w in filters.panel(p) if w in SET["words"]],
            )

    def test_pre_readout(self):
        rng = np.random.default_rng(418)
        from discovery.geometry import readout
        from quality.fit import encode

        image = rng.uniform(0, 255, size=(192, 192, 3)).astype("f")
        state = encode(image, np.ones((192, 192), "f"), np.zeros((192, 192), "f"))
        np.testing.assert_array_equal(readout(tiles(state)), draw(image))

    def test_aggregate(self):
        rows = read("weight-rows")
        self.assertEqual(signal.summarize(rows, read("evaluation")), read("signals"))
        for d in rows.values():
            for v in d.values():
                for row in v:
                    np.testing.assert_allclose(np.sum(row["shares"], 1), 1, atol=1e-6)
                    self.assertEqual(sum(row["motifs"]), row["cells"])
                    self.assertEqual(sum(row["indices_without_votes"]), row["cells"])

    def test_votes(self):
        links = np.zeros((64, 8, 64))
        local = np.zeros((5, 5), int)
        local[2, 2] = 3
        winners = local.copy()
        winners[1, 3] = 7
        links[3, 2, 7] = 2.0
        v = votes.advantage(links, local, winners)
        self.assertAlmostEqual(float(v[1, 3]), 0.36)
        self.assertEqual(np.count_nonzero(v), 1)
        self.assertEqual(votes.report(), read("votes"))

    def test_interventions(self):
        data = read("interventions")
        self.assertEqual(
            set(data), {k for k, (_, t, _) in tasks().items() if len(t) == 1}
        )
        self.assertEqual(intervene.summarize(data), read("effects"))
        for row in data.values():
            for k, (_, _, outside) in row["values"].items():
                if k != "rgb8":
                    self.assertEqual(outside, 0)
        with ZipFile(ROOT / "images.zip") as arc:
            for k in ["p000", "p002", "p003"]:
                d = data[k]
                w, s = d["word"], d["seed"]
                z = plan(w, s)
                a, b = intervene.support(z)
                ref = np.array(Image.open(BytesIO(arc.read(k + ".png"))))
                for key, r in d["values"].items():
                    img = decode(intervene.redraw(z, w, s, key))
                    delta = abs(img.astype(float) - ref)
                    np.testing.assert_allclose(
                        [
                            delta[a].mean(),
                            (delta[a] > 0).any(1).mean(),
                            (delta[~b] > 0).any(1).sum(),
                        ],
                        r,
                    )
