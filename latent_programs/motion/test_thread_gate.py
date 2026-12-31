import unittest

import numpy as np

from . import strip, thread, thread_gate


class GateTest(unittest.TestCase):
    def test_reversed_colors(self):
        cloud, _, _, _ = strip.layout(2048)
        model = strip.read(strip.pack(cloud, np.full(len(cloud), 119, np.uint8)))
        ids = thread.bind(model, thread.encode(np.full((8, 2), 60)))
        model.cloud[ids[8:12], 4] = 31
        model.cloud[ids[4:8], 4] = 31
        a = thread_gate.evidence(model, ids)
        self.assertEqual(a["matched"][0], 0)
        self.assertGreater(a["ordered"][0], 60)
        self.assertGreater(a["matched"][2], 35)
        self.assertTrue(thread_gate.decide(a["matched"], 5)[0])
        self.assertFalse(thread_gate.decide(a["matched"], 23)[0])
        with self.assertRaises(ValueError):
            thread_gate.evidence(model, ids[::-1])
