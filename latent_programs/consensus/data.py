from pathlib import Path

ROOT = Path("run/consensus")
FIXED = ROOT / "fixed"
CACHE = Path("cache/consensus")
MODELS = ["previous", "bounded", "isolated"]
METHODS = ["generic", "own", "shifted", "isolated"]
PANELS = ["recurrence", "coherence", "extent"]
