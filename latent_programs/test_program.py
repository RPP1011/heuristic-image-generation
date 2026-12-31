import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from codec import blocks, encode, heldout, manual, unpack
from prepare import resize
from program import Model, recolor


class TestProgram(unittest.TestCase):
    def setUp(self):
        self.m = Model()
        self.code, _ = self.m.generate("sky", 4)

    def test_dictionary(self):
        for b in [manual(), self.m.book]:
            self.assertEqual(b.shape, (256, 16))
            np.testing.assert_allclose(b.mean(1), 0, atol=1e-5)
            np.testing.assert_allclose((b * b).mean(1), 1, atol=1e-5)
        x = np.arange(128**2).reshape(1, 128, 128)
        np.testing.assert_array_equal(unpack(blocks(x)), x)

    def test_flat(self):
        x = np.zeros((1, 128, 128, 3), np.uint8)
        x[..., 1] = 255
        code = encode(x, self.m.book)[0]
        np.testing.assert_array_equal(self.m.decode(code), x[0])
        self.assertFalse(code[..., 4].any())
        p, w = self.m.attention(code, 0, 0)
        self.assertAlmostEqual(p.sum(), 1)
        self.assertFalse(w.any())

    def test_local_edit(self):
        mask = np.zeros((32, 32), bool)
        mask[8:12, 3:5] = True
        after = recolor(self.code, mask, [56, -56, 15])
        np.testing.assert_array_equal(after[..., 3:], self.code[..., 3:])
        changed = (self.m.decode(self.code) != self.m.decode(after)).any(-1)
        self.assertTrue(changed.any())
        self.assertFalse(changed[~mask.repeat(4, 0).repeat(4, 1)].any())

    def test_masked_attention(self):
        code = self.code.copy()
        code[..., 4] = 5
        p, w = self.m.attention(code, 4, 17)
        code[4, 17, 3] ^= 255
        q, v = self.m.attention(code, 4, 17)
        np.testing.assert_array_equal(p, q)
        np.testing.assert_array_equal(w, v)
        self.assertEqual(w[4, 17], 0)
        self.assertAlmostEqual(float(w.sum()), 1, places=5)
        self.assertAlmostEqual(float(p.sum()), 1, places=5)

    def test_text(self):
        m = self.m
        p, f = m.distribution("sky")
        self.assertIn("sky", f)
        self.assertFalse(np.allclose(p, m.distribution("")[0]))
        self.assertEqual(m.ground(self.code, "sky").shape, (32, 32))
        np.testing.assert_array_equal(m.generate("sky", 4)[0], self.code)
        with self.assertRaises(ValueError):
            m.edit(self.code, "zzqqzz", np.ones((32, 32), bool))
        a, _ = m.edit(self.code, "blue", np.eye(32, dtype=bool))
        self.assertTrue(np.array_equal(a[0, 1], self.code[0, 1]))

    def test_pointer_loader(self):
        with patch("program.np.load", wraps=np.load) as load:
            heat = self.m.ground(self.code, "sky")
            self.m.ground(self.code, "sky road")
            np.testing.assert_array_equal(heat, self.m.ground(self.code, "sky"))
            with self.assertRaises(ValueError):
                self.m.ground(self.code, "zzqqzz")
            load.assert_called_once_with(self.m.folder / "ground.npz")

    def test_mask_uses_transparency(self):
        # Opaque dark pixels can have the same luminance as transparent ones.
        pixels = np.zeros((128, 128, 4), dtype=np.uint8)
        pixels[:, 64:, 3] = 255
        stream = io.BytesIO()
        Image.fromarray(pixels).save(stream, format="PNG")
        mask = resize(stream, "edit")
        self.assertTrue((mask[:, :64] == 255).all())
        self.assertFalse(mask[:, 64:].any())

    def test_split(self):
        keys = np.arange(10000)
        self.assertTrue(0.09 < heldout(keys).mean() < 0.11)
        np.testing.assert_array_equal(heldout(keys), heldout(keys.astype("int32")))


if __name__ == "__main__":
    unittest.main()
