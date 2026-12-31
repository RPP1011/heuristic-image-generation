import tempfile
import unittest
from pathlib import Path

import numpy as np

from branches.decoder import compare
from branches.editor import Edit


class EditTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(43).integers(
            256, size=(24, 32, 3), dtype=np.uint8
        )

    def test_render_and_replay(self):
        for second in [False, True]:
            with self.subTest(second=second), tempfile.TemporaryDirectory() as folder:
                state = Edit.encode(self.rgb, second=second)
                original = state.render()
                method = "two_slot" if second else "baseline"
                np.testing.assert_array_equal(
                    original, compare(self.rgb[None], state.book)[method][0]
                )
                state.shift(state.at(4, 8, 1), [31, -31, 8])
                changed = state.render()
                diff = (original != changed).any(-1)
                self.assertTrue(diff.any())
                diff[8:12, 4:8] = False
                self.assertFalse(diff.any())
                state.shift(state.at(4, 8, 10), [-8, 3, 10])
                path = Path(folder) / "state.npz"
                state.save(path)
                loaded = Edit.load(path)
                self.assertEqual(loaded.source, state.source)
                np.testing.assert_array_equal(loaded.render(), state.render())
                loaded.undo()
                np.testing.assert_array_equal(loaded.render(), changed)
                loaded.undo()
                np.testing.assert_array_equal(loaded.render(), original)

    def test_program_binding(self):
        state = Edit.encode(self.rgb)
        program = {
            "source": state.source,
            "nodes": [state.at(12, 10, 6)],
            "delta": [3, 1, -8],
        }
        with self.assertRaises(ValueError):
            state.apply({**program, "nodes": [1, 2, 1]})
        self.assertEqual(state.operations, [])
        state.apply(program)
        for other in (
            Edit.encode(self.rgb, mode="full"),
            Edit.encode(self.rgb, second=True),
            Edit.encode(self.rgb[::-1]),
        ):
            with self.assertRaises(ValueError):
                other.apply(program)
        with self.assertRaises(ValueError):
            state.at(32, 0)
