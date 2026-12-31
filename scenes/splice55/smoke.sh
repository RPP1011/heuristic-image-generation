#!/bin/bash
# Run from scenes/splice55. No network, photos, evaluator, or GPU required.
set -eu
source env.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
python -m zipfile -e examples.zip "$d"
python draw_scene.py --replay "$d/one-splice.json" --out "$d/again.png"
cmp "$d/one-splice.png" "$d/again.png"
python draw_scene.py --replay "$d/one-splice.json" --share .70 --swap --out "$d/edit.png"
if cmp -s "$d/again.png" "$d/edit.png";then exit 1;fi
python - "$d" <<'PY'
from draw_scene import *
import sys
d=Path(sys.argv[1])
db=model();atlas=Atlas()
for record in json.loads((d/'index.json').read_text()):
    f=d/record['file']
    i,j=map(int,record['key'].split('-'))
    s=read('holdout')[i]
    engine=f.stem.split('-')[-1]
    p=prepare(db,atlas,s['text'],s['seeds'][j],engine=='stage',engine=='stage')
    raw=encode(picture(atlas,p))
    assert raw==f.read_bytes()
    assert sha(raw)==read('fresh_hashes')[engine][record['key']][0]
    assert json.loads(f.with_suffix('.json').read_text())['layers']==p['layers']
for name in ['atlas','examples','objects','gallery']:
    with zipfile.ZipFile(name+'.zip') as z:assert z.testzip() is None
PY
cp results.json panels.json "$d"
python results.py >/dev/null
python panel_report.py >/dev/null
cmp "$d/results.json" results.json
cmp "$d/panels.json" panels.json
echo VERIFIED
