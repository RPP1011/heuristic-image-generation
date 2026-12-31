"""Locations of training observations and disjoint proposal archives."""

from pathlib import Path

ROOT = Path("run/distinctive")
FIXED = ROOT / "fixed"
CACHE = Path("cache/distinctive")
SPLITS = {"recurrence": ("proposals", "word"), "coherence": ("predictions", "previous")}
