"""Rule learning controls and predictions on unseen, anonymous measurements."""

import json
import unittest

import numpy as np

from . import label_probe, label_rules, region_primitives, vote_rules


class Rules(unittest.TestCase):
    def setUp(self):
        self.f = {"rail": np.repeat([1, 1, 0, 0], 4), "rib": np.repeat([1, 0, 1, 0], 4)}
        self.groups = np.tile(np.arange(4), 4)
        self.pos = self.f["rail"] & self.f["rib"]

    def test_conjunction_and_separate_label(self):
        a = label_rules.discover(self.f, self.pos, self.groups)
        b = label_rules.discover(self.f, self.f["rib"], self.groups)
        self.assertEqual({c[0] for c in a["clauses"][0]["all"]}, {"rail", "rib"})
        for model, y in ((a, self.pos), (b, self.f["rib"])):
            recovered = json.loads(json.dumps(model))
            np.testing.assert_array_equal(label_rules.score(self.f, recovered) > 0, y)

    def test_single_photo_is_not_support(self):
        for module in (label_rules, vote_rules):
            m = module.discover(self.f, self.pos, np.zeros(len(self.pos)))
            self.assertFalse((module.score(self.f, m) > 0).any())

    def test_signed_comparisons(self):
        for y in [self.f["rail"], 1 - self.f["rail"]]:
            m = vote_rules.discover(self.f, y, self.groups)
            self.assertEqual(len(m["tests"]), 1)
            np.testing.assert_array_equal(vote_rules.score(self.f, m) > 0, y)

    def test_contours_measure_repeated_edges(self):
        g = np.zeros((100, 160), "u1")
        g[20:80:4, 50:80] = 230
        rects = np.array([[50, 20, 80, 80], [90, 20, 120, 80]])
        f = region_primitives.measurements(g, rects)
        self.assertGreater(f["down"][0], f["down"][1])
        np.testing.assert_equal(f["width"][0], f["width"][1])
        with self.assertRaises(ValueError):
            region_primitives.measurements(g, [[-1, 2, 4, 8]])

    def test_independent_scoring_and_latent(self):
        g = np.zeros((106, 160), "u1")
        g[12:83, 41:87] = 130
        g[47:56, 16:81] = 60
        q, _ = region_primitives.proposals(g)
        self.assertTrue(len(q))
        program = {
            "form": "panel",
            "clauses": [{"all": [["width", ">=", 0]], "weight": 0.75}],
        }
        models = {"display": program, "sky": program}
        results = label_probe.detect(g, models)
        for role, poly, score in results:
            other = label_probe.detect(g, {role: program})
            np.testing.assert_array_equal(poly, other[0][1])
            self.assertEqual(score, other[0][2])
        z, log = label_probe.encode(g, {"display": program}, "test")
        piece = z["structure"]["pieces"][0]
        self.assertEqual(piece["role"], "display")
        self.assertNotIn("parent", piece)
        self.assertNotIn("score", piece)
        self.assertEqual(log[0]["score"], 0.75)
        self.assertFalse(label_probe.detect(g, models, "votes"))

    def test_bank_and_empty_image(self):
        bank = json.loads(label_probe.BANK.read_bytes())
        self.assertEqual(len(bank), 178)
        self.assertEqual(sum(bool(v["clauses"]) for v in bank.values()), 113)
        for method in ["clauses", "votes", "contour"]:
            self.assertEqual(
                label_probe.detect(np.zeros((4, 4), "u1"), bank, method), []
            )


class Relations(unittest.TestCase):
    def test_offset_scale_and_duplicate_exclusion(self):
        from . import label_pairs

        box = np.array([0, 0, 40, 80])
        top = np.array([15, 0, 25, 10])
        base = top + [0, 70, 0, 70]
        examples = [(i, "person", "head", box * i, top * i) for i in range(1, 7)]
        self.assertEqual(label_pairs.learn(examples[:1] * 8), {})
        rule = label_pairs.learn(examples)["person"]["head"]
        for factor in [1, 4]:
            q = np.stack([box, top, base]) * factor

            def evidence(v, q=q):
                return label_pairs.support(q, np.array([0]), np.array(v), rule)[0]

            self.assertEqual(evidence([1, 0, 0]), 0)
            self.assertGreater(evidence([0, 1, 0]), evidence([0, 0, 1]))
