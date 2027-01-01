"""Regression checks for shared bindings and shape transfer."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

import numpy as np

from tabby.patterns import coverage, pattern_for
from tabby.program import signal, visibility

from .primitive import infer
from .transfer import probes


def panel():
    return {
        "patterns": {
            "coat": {
                "type": "stripes",
                "pitch": 12,
                "color": [200, 140, 51],
                "duty": 0.5,
            }
        },
        "groups": {
            "body": {"pivot": [128, 128], "pattern": "coat"},
            "child": {"pivot": [144, 134], "parent": "body"},
        },
        "surfaces": {
            "page": {
                "parent": "body",
                "depth": 1,
                "pattern": None,
                "tilt": False,
                "outline": [-1, -1, 257, -1, 257, 257, -1, 257],
                "tone": {"base": [254, 254, 254]},
            },
            "patch": {
                "parent": "child",
                "depth": 2,
                "tilt": False,
                "outline": [84, 84, 172, 84, 172, 172, 84, 172],
                "tone": {"base": [10, 20, 30]},
            },
        },
    }


class Stripes(unittest.TestCase):
    def test_motion_and_local_override(self):
        scene = panel()
        owner = visibility(scene)
        a = signal(scene)
        np.testing.assert_array_equal(a[128, 134], [200, 140, 51])
        np.testing.assert_array_equal(a[134, 134], [10, 20, 30])
        np.testing.assert_array_equal(a[128, 64], [254] * 3)
        scene["surfaces"]["patch"]["pattern"] = "coat"
        b = signal(scene)
        np.testing.assert_array_equal(visibility(scene), owner)
        np.testing.assert_array_equal(b[134, 134], a[128, 134])
        np.testing.assert_array_equal(b[128, 134], a[134, 134])
        scene["groups"]["child"]["shift"] = [0, 7]
        np.testing.assert_array_equal(signal(scene)[141, 134], b[134, 134])

    def test_invalid_bindings(self):
        scene = panel()
        patch = scene["surfaces"]["patch"]
        for value in [
            "missing",
            {"use": "coat", "pitch": 0},
            {"use": "coat", "color": [2, 3, 4]},
        ]:
            patch["pattern"] = value
            with self.assertRaises(ValueError):
                pattern_for(scene, patch)
        for values in [np.zeros(20), np.arange(20), np.nan * np.ones(20)]:
            with self.assertRaises(ValueError):
                infer(np.column_stack([np.arange(20), np.ones(20)]), values)

    def test_unseen_shape(self):
        for scores in probes():
            for source in ("probes", "gray"):
                self.assertGreater(scores[source], 0.90)
                self.assertGreater(scores[source], scores["base_only"])
                self.assertGreater(scores[source], scores[source + "_shift"])

    @unittest.skipUnless(shutil.which("node"), "requires Node.js")
    def test_browser_matches_spatial_field(self):
        scene = panel()
        scene["patterns"]["coat"].update(angle=-63, bend=0.15, phase=0.457, pitch=7.3)
        xy = np.random.default_rng(44).uniform(-100, 300, (512, 2))
        script = """
        import {patternFor,stripeCoverage} from './docs/patterns.mjs';
        import {readFileSync} from 'node:fs';
        const {scene,xy}=JSON.parse(readFileSync(0,'utf8'));
        const p=patternFor(scene,scene.surfaces.patch,.75);
        console.log(JSON.stringify(xy.map(([x,y])=>stripeCoverage(p,x,y))));
        """
        actual = json.loads(
            subprocess.check_output(
                ["node", "--input-type=module", "-e", script],
                input=json.dumps({"scene": scene, "xy": xy.tolist()}),
                text=True,
                cwd=Path(__file__).resolve().parents[2],
            )
        )
        expected = coverage(pattern_for(scene, scene["surfaces"]["patch"]), xy, 0.75)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
