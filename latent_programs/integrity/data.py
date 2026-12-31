from pathlib import Path

ROOT = Path("run/integrity")
CACHE = Path("cache/integrity")
SHIFT = ROOT / "shift"
GROUPS = ["previous", "shifted", "aligned"]
METHODS = ["language", "shape", "shifted", "aligned"]
