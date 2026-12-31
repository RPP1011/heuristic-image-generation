"""Integrity checks on the published models. Does not need source or test data."""
import json
import hashlib
import unittest

from .plates import OUT, WORDS, METHODS
from .checks import names


class TestPrograms(unittest.TestCase):
    def test_voters_are_distinct_and_observed(self):
        for method in METHODS:
            p=json.loads((OUT/(method+".json")).read_text())
            self.assertEqual(list(p),WORDS)
            for word,v in p.items():
                self.assertTrue(v["parts"],word)
                for piece in v["parts"]:
                    voters=set(piece["sources"])
                    self.assertGreaterEqual(len(voters),3)
                    self.assertEqual(len(voters),len(piece["sources"]))
                    self.assertTrue(voters <= set(range(48)))
                    if method=="strokes":
                        self.assertIn(v["anchor"],voters)
                    elif method=="pixels":
                        self.assertNotIn(v["anchor"],voters)
                    else:
                        self.assertNotIn(v["excluded"],v["neighbors"])
                        self.assertTrue(voters<=set(v["neighbors"]))
                    self.assertTrue(all(0<=t<=255 for pt in piece["points"] for t in pt))

    def test_same_support_for_alignment_control(self):
        a,b=[json.loads((OUT/(k+".json")).read_text()) for k in ("consensus","unaligned")]
        for word in WORDS:
            for k in ("neighbors","reflected","excluded"):
                self.assertEqual(a[word][k],b[word][k])

    def test_blind_guesses_replay(self):
        self.assertEqual(names(),json.loads((OUT/"checks.json").read_text())["blind"])

    def test_edits(self):
        for method in METHODS:
            data=json.loads((OUT/(method+"-edits.json")).read_text())
            self.assertEqual(set(data),set(WORDS))
            self.assertTrue(all(v["changed"]>0 for v in data.values()))

    def test_photo_freeze(self):
        for path,digest in json.loads((OUT/"photos/freeze.json").read_text()).items():
            with open(path,"rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(),digest,path)
