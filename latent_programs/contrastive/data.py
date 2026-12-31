"""The earlier photographs, narration and two development panels."""

from pathlib import Path

ROOT = Path("run/contrastive")
FIXED = ROOT / "all"
CACHE = Path("cache/contrastive")
METHODS = ["previous", "spatial", "all", "random", "conditioned"]
PANELS = ("recurrence", "coherence")
