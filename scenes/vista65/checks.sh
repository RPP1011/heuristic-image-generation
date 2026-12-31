#!/bin/bash
set -eu
source env.sh
sha256sum -c frozen.txt
d=$(mktemp -d)
cp results.json audit.json "$d/"
python results.py
cmp results.json "$d/results.json"
python audit.py
cmp audit.json "$d/audit.json"
python -m zipfile -e kit.zip "$d"
python -m zipfile -e examples.zip "$d"
for f in fields poses vectors strokes parts;do ln -s "$PWD/$f.zip" "$d/$f.zip";done
(
 cd "$d"
 unset PYTHONPATH
 python draw.py --replay natural-24.json --horizon 0.10 --out shift.png
 python draw.py --replay natural-24.json --swap snow grass --out thaw.png
 python draw.py "a mountain" --seed 27 --out ridge.png
 python - <<'PY'
from draw import *
import sys
for path in sorted(Path().glob('*-??.json')):
    p=json.loads(path.read_text())
    assert encode(replay(p))==path.with_suffix('.png').read_bytes()
    i=int(path.stem.split('-')[1])
    q=read('holdout' if path.stem.startswith('fresh') else 'natural')[i]
    e=Vista()
    assert encode(e.render(e.plan(q['text'],q['seeds'][0])))==path.with_suffix('.png').read_bytes()
    print(path,'EXACT')
p=read('natural-24')
for name in ['shift','thaw']:
    v=read(name)
    assert v['sha256']!=p['sha256'] and v['layers']==p['layers']
assert read('ridge')['field'] and not read('ridge')['layers']
assert not any(m in sys.modules for m in ['torch','open_clip','diffusers'])
PY
)
echo PASSED
