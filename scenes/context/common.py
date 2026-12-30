from pathlib import Path
import sys
import json
import cv2 as cv

ROOT = Path(__file__).resolve().parent
if not (ROOT/'bank.py').exists():
    sys.path.insert(0, str(ROOT.parent))
cv.setNumThreads(1)


def prompts():
    return json.loads(Path('prompts.json').read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
