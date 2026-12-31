from pathlib import Path

PANELS = ("recurrence", "coherence", "extent")

ROOT = Path("run/claims")
FIXED = ROOT / "fixed"
CACHE = Path("cache/claims")
METHODS = ["interior", "point", "gesture", "shifted", "exchanged", "claims"]
GROUPS = ["previous", "fixed", "regrouped"]
