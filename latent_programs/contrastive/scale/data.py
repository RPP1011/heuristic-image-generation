from contrastive.data import CACHE as PARENT_CACHE
from contrastive.data import ROOT as PARENT

ROOT = PARENT / "scale"
CACHE = PARENT_CACHE / "scale"
PANELS = ("recurrence", "coherence", "extent")
METHODS = ["previous", "always", "old_area", "permutation", "gesture"]
GROUPS = ["previous", "conditioned", "gesture"]
