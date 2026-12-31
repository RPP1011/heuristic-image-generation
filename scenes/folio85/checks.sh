#!/bin/bash
set -eu
source env.sh
bash archives.sh
sha256sum -c frozen.txt
python -m compileall -q ./*.py
python -m zipfile -e logs.zip .
d=$(mktemp -d)
for n in compare results pairs review quality local exchange novelty position coverage85 group85;do cp "$n.json" "$d/";done
python compare.py
python pair.py
python results.py
python novelty.py --report
python exchange.py report
python coverage85.py
python group85.py report
python position.py --report
python local.py --report
python review.py --report
python quality.py --report
for n in compare results pairs review quality local exchange novelty position coverage85 group85;do cmp "$d/$n.json" "$n.json";done
python -m zipfile -e kit.zip "$d/kit"
for f in folio.py pigment.py stage84.py select84.py atmosphere.py ground.py mend.py consensus.py alloy.py learn.py motion.py enact.py context.py tailor.py drape.py bodyfit.py;do cmp "$f" "$d/kit/$f";done
cmp draw.py "$d/kit/draw.py"
(
 cd "$d/kit";unset PYTHONPATH
 python - <<'PY'
from draw import *
assert len(list(Path().glob('*-??.json')))==8
for f in Path().glob('*-??.json'):
    p=json.loads(f.read_text())
    assert sha(encode(replay(p)))==p['sha256']
    print(f,'portable exact')
PY
 python draw.py --replay focus-00.json --layer 0 --place 0.3 0.55 0.4 --out edit.png
 python draw.py --replay focus-00.json --layer 0 --surface alloy --shape-mix .55 --palette-mix .6 --out tip.png
 python draw.py --replay focus-00.json --toggle-background --out hidden.png
 python draw.py --replay hidden.json --toggle-background --out restored.png
 python draw.py --replay focus-00.json --scenery-from focus-01.json --out changed.png
 python draw.py --replay focus-00.json --horizon .15 --out horizon.png
 python draw.py --replay focus-00.json --toggle-light --out unlit.png
 python draw.py --replay unlit.json --fit 0 --out independent.png
 python - <<'PY'
import json
from pathlib import Path
s=[json.loads(Path(n+'.json').read_text())['sha256'] for n in ['focus-00','hidden','restored','changed','horizon']]
assert s[0]==s[2] and len(set(s))==4
a,b=[json.loads(Path(n+'.json').read_text()) for n in ['focus-00','edit']]
p=json.loads(Path('tip.json').read_text())
assert p['sha256']!=a['sha256'] and p['layers'][0]['fusion']['rule']=='alloy'
assert b['layers'][0]['x']==.3
assert a['sha256']!=b['sha256'] and a['layers'][1:]==b['layers'][1:]
PY
)
python - "$d/kit" <<'PY'
import sys,json
from pathlib import Path
from plan import read
for name,m in [('unlit','fitted'),('independent','region')]:
    p=Path(sys.argv[1])/(name+'.json')
    assert json.loads(p.read_text())['sha256']==read('focus_hashes')[m]['00-0'][0]
PY
python - <<'PY'
from folio import engine,METHODS
from plan import read,sha
from stream import encode
import sys
for m in METHODS:
    e=engine(m)
    n=0
    for g in ('focus','natural','fresh'):
        ps=read('holdout' if g=='fresh' else g)
        rows=read(g+'_'+m)
        for i in (2,11,len(ps)//2,len(ps)-1):
            for j,seed in enumerate(ps[i]['seeds']):
                p=e.plan(ps[i]['text'],seed)
                assert sha(encode(e.render(p)))==rows[f'{i:02d}-{j}']['sha'],(m,g,i,j)
                n+=1
    print(m,n,'exact',flush=True)
assert not any(m in sys.modules for m in ('sklearn','torch','diffusers','open_clip'))
PY
echo CHECKED
