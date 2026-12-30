import json
from pathlib import Path
import unittest

import numpy as np
from captions import Grounder
from language import parse
from distilled import Distilled


class TestScenes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = Distilled('fused.npz')
        cls.names = cls.gen.groups

    def test_limits(self):
        for s in ('five cows', 'dog above two cats', 'a galactic observatory', 'dog and'):
            with self.assertRaises(ValueError):
                parse(s, self.names)

    def test_colors(self):
        a = parse('A red orange above an orange bird', self.names)
        self.assertEqual(a['direction'], 'above')
        self.assertEqual(a['objects'], [dict(name='orange', color='red'), dict(name='bird', color='orange')])

    def test_repeat(self):
        a, x = self.gen.render('four bears', 17, side=256)
        b, y = self.gen.render('four bears', 17, side=256)
        self.assertEqual(x, y)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(x), 4)
        self.assertEqual(a.shape, (256, 256, 3))

    def test_caption(self):
        p, evidence = Grounder().compile('A dog chasing a red frisbee through a field of tall wildflowers at dusk')
        self.assertTrue(evidence)
        self.assertIn(dict(name='frisbee', color='red'), p['objects'])

    def test_reversal(self):
        rows = [self.gen.render('dog '+r+' of a cat', 34, side=256)[1] for r in ('left','right')]
        self.assertLess(rows[0][0]['box'][0], rows[0][1]['box'][0])
        self.assertGreater(rows[1][0]['box'][0], rows[1][1]['box'][0])

    @unittest.skipUnless(Path('ge.jsonl').exists(), 'download benchmark metadata to check parsing')
    def test_prompts(self):
        lines = Path('ge.jsonl').read_text().splitlines()
        self.assertEqual(len(lines), 553)
        for line in lines:
            parsed = parse(json.loads(line)['prompt'], self.names)
            self.assertIn(len(parsed['objects']), range(1, 5))


if __name__ == '__main__':
    unittest.main()
