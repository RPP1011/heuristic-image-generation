#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
d=$(mktemp -d)
cp results.json compare.json contrast.json audit.json review.json "$d/"
python results.py
python compare.py
python contrast.py --report
python audit.py --report
python panel.py --report
for f in results compare contrast audit review;do cmp "$f.json" "$d/$f.json";done
python -m zipfile -e kit.zip "$d"
python -m zipfile -e examples.zip "$d"
(
 cd "$d"
 unset PYTHONPATH
 python draw.py --method illustration 'A whale and a red balloon' --setting coast --out sea.png
 python draw.py --replay sea.json --layer 0 --replace shark --tone pink --out edit.png
 python draw.py --replay natural-06.json --out pair.png
 cmp pair.png natural-06.png
 python - <<'PY'
from draw import *
import sys
assert not any(m in sys.modules for m in ('sklearn','torch','diffusers','open_clip'))
for f in sorted(Path().glob('*-??.json')):
    p=json.loads(f.read_text())
    assert encode(replay(p))==f.with_suffix('.png').read_bytes()
    print(f,'EXACT')
v,w=read('sea'),read('edit')
assert v['layers'][1]==w['layers'][1]
assert w['layers'][0]['material']=='shark' and w['layers'][0]['tone']=='pink'
assert w['sha256']!=v['sha256']
PY
)
for f in atlas regions fields poses vectors strokes parts;do ln -s "$PWD/$f.zip" "$d/$f.zip";done
(
 cd "$d"
 unset PYTHONPATH
 python draw.py --case 6 --out test.png
 cmp natural-06.png test.png
)
python - <<'PY'
from draw import *
import sys
for m in ARMS:
    e=Glaze(m)
    n=0
    for g in ('natural','fresh'):
        ps=read('holdout' if g=='fresh' else g)
        rows=read(g+'_'+m)
        for i in (0,6,len(ps)//2,len(ps)-1):
            for j,seed in enumerate(ps[i]['seeds']):
                p=e.plan(ps[i]['text'],seed)
                assert sha(encode(e.render(p)))==rows[f'{i:02d}-{j}']['sha']
                n+=1
    print(m,n,'exact',flush=True)
assert not any(m in sys.modules for m in ('sklearn','torch','diffusers','open_clip'))
PY
echo CHECKED
