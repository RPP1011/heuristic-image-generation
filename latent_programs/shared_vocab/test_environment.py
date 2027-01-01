"""Camera-frame visibility, hidden-pixel, panel grouping and conservative-placement checks."""

import unittest
from copy import deepcopy

import numpy as np

from tabby.program import signal, visibility

from .environment import check_proposal, fit_environment, visible_frame
from .library import Library


class EnvironmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = Library()

    def test_hidden_values_do_not_influence_fit(self):
        yy, xx = np.mgrid[:256, :256]
        image = np.stack(
            [xx * 0.6 + 30, yy * 0.6 + 20, 30 + xx * 0.2 + yy * 0.3], -1
        ).astype("u1")
        image[72:124, 34:122] = 230
        z = {
            "vocabulary": self.lib.version,
            "instances": [{"concept": "apple", "size": 100, "position": [175, 142]}],
        }
        offset = np.zeros(2)
        visible = visible_frame(self.lib, z, image.shape[:2], offset)
        self.assertFalse(visible[142, 175])
        env = fit_environment(image, offset, visible)
        altered = image.copy()
        altered[~visible] = [255, 10, 255]
        self.assertEqual(env, fit_environment(altered, offset, visible))
        old = self.lib.expand(z)
        new = self.lib.expand({**z, "environment": env})
        np.testing.assert_array_equal(
            visibility(old, size=64) > 1,
            visibility(new, size=64) > len(new["surfaces"]) - len(old["surfaces"]) + 1,
        )
        self.assertEqual(old["groups"]["apple_1"], new["groups"]["apple_1"])

    def test_panel_group(self):
        im = np.full((150, 256, 3), 90, "u1")
        im[41:103, 27:101] = [215, 224, 250]
        im[57:90, 44:63] = [40, 40, 100]
        offset = np.array([0, 53])
        env = fit_environment(im, offset, np.ones(im.shape[:2], bool))
        regions = env["regions"]
        panel = next(i for i, r in enumerate(regions) if "rim" in r)
        self.assertTrue(any(r.get("parent") == panel for r in regions))
        z = {"vocabulary": self.lib.version, "instances": [], "environment": env}
        before = signal(self.lib.expand(z))
        regions[panel]["shift"] = [100, 0]
        after = signal(self.lib.expand(z))
        np.testing.assert_array_equal(before[96:148, 30:97], after[96:148, 130:197])
        np.testing.assert_array_equal(before[:60], after[:60])
        broken = deepcopy(z)
        for r in broken["environment"]["regions"]:
            if r.get("parent") == panel:
                del r["parent"]
        self.assertGreater(np.abs(signal(self.lib.expand(broken)) - after).sum(), 10000)

    def test_unverified(self):
        z = {
            "vocabulary": self.lib.version,
            "instances": [
                {"concept": "potted_plant", "position": [128, 128], "size": 130}
            ],
        }
        gray = np.full((256, 256, 3), 161, "u1")
        self.assertFalse(check_proposal(self.lib, z, gray, np.zeros(2))["accepted"])
        photo = signal(self.lib.expand(z)).round().astype("u1")
        self.assertTrue(check_proposal(self.lib, z, photo, np.zeros(2))["accepted"])

    def test_small_frames_and_budget(self):
        self.assertIsNone(
            fit_environment(
                np.zeros((8, 80, 3), "u1"), np.zeros(2), np.ones((8, 80), bool)
            )
        )
        im = np.random.default_rng(13).integers(0, 256, (90, 132, 3), dtype="u1")
        for n in (0, 4):
            env = fit_environment(im, np.zeros(2), np.ones(im.shape[:2], bool), n)
            self.assertLessEqual(len(env.get("regions", [])), n)

    def test_structure_retains_geometry_across_texture_changes(self):
        from .structure import infer_structure

        codes = []
        for seed in range(4):
            im = np.full((256, 256, 3), 66, "u1")
            im[40:94, 90:166] = [210, 230, 240]
            im[47:88, 96:159] = np.random.default_rng(seed).integers(
                150, 255, size=(41, 63, 3)
            )
            for y in range(132, 245, 24):
                im[y : y + 3, 44:212] = 200
            codes.append(infer_structure(im, np.zeros(2), np.ones((256, 256), bool)))
        self.assertTrue(all(r == codes[0] for r in codes))
        self.assertEqual(len(codes[0]["panels"]), 1)
        repeat = codes[0]["repeats"][0]
        self.assertEqual((repeat["count"], repeat["spacing"]), (5, 24))
        z = {"vocabulary": self.lib.version, "structure": codes[0], "instances": []}
        before = signal(self.lib.expand(z))
        repeat["count"] = 3
        after = signal(self.lib.expand(z))
        np.testing.assert_array_equal(before[:190], after[:190])
        self.assertGreater(abs(before[190:] - after[190:]).sum(), 1000)

    def test_strict_rejects_appearance_and_unbounded_fields(self):
        z = {"vocabulary": self.lib.version, "structure": {}, "instances": []}
        for extra in [
            {"environment": {"base": [1, 2, 3]}},
            {"background": [1, 2, 3]},
            {"structure": {"outline": [1, 2, 3, 4, 5, 6]}},
            {
                "structure": {
                    "panels": [
                        {"position": [64, 64], "size": [60, 60], "base": [0, 0, 0]}
                    ]
                }
            },
            {
                "instances": [
                    {
                        "concept": "cat",
                        "position": [64, 64],
                        "size": 64,
                        "color": [100, 20, 30],
                    }
                ]
            },
            {"instances": [{"concept": "cat", "position": [64.01, 64], "size": 64}]},
        ]:
            with self.assertRaisesRegex(ValueError, "Invalid structural latent"):
                self.lib.expand({**z, **extra})
