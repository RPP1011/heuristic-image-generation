"""Plan a new image or replay a portable drawing with edited geometry."""
import argparse
from stream import *
from scope import Scope,execute,ARMS
from space import Space
ARMS=(*ARMS,'space')
from plan import sha
import re

class Live(Space):
    # An injected count should not vote for an unrelated class in the fallback lexicon.
    def rewrite(self,text):
        query,trace=super().rewrite(text)
        tones='|'.join([*COLORS,'hueorange'])
        return re.sub(r'\bone\s+(?=(?:'+tones+r')\s+)','1 ',query,flags=re.I),trace


def mix(p,value):
    op=p['operator']
    a,b=op['endpoints']
    for q,x,y in zip(p['layers'],a,b):
        for f in ['x','y','extent']:
            q[f]=round((1-value)*x[f]+value*y[f],6)
    op['mix']=value
    op['order']=op['learned_order'] if value else [0,1]

def annotate(e,p):
    op=p.get('operator')
    if op:
        neutral=Scope('bound').plan(p['text'],p['seed'])
        assert [q['donors'] for q in p['layers']]==[q['donors'] for q in neutral['layers']]
        op['endpoints']=[[{f:l[f] for f in ['x','y','extent']} for l in r['layers']] for r in [neutral,p]]
        op['learned_order']=op['order']
        op['mix']=1.
    return p
def embed(e,p):
    annotate(e,p)
    ids={i for l in p['layers'] for i in l['donors']}
    images={i for l in p['layers'] for i in l['images']}
    bank={r['image']:r for name in ['sources','extra_sources'] for r in read(name)}
    p['credits']=[bank[i] for i in sorted(images)]
    p['changes']='Traced, deformed, shaded, tinted and composited.'
    p['license']='COCO and LVIS annotations CC BY 4.0. Adaptations CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/'
    p['assets']={str(i):e.lib.get(i) for i in sorted(ids)}
    p['strokes']={str(i):e.lib.strokes(i) for i in sorted(ids)}
    p['parts']={str(i):e.lib.recipe(i) for i in sorted(ids)}
    return p

class Portable:
    def __init__(self,p):self.p=p
    def recipe(self,k):return self.p['parts'][str(k)]
    def strokes(self,k):return self.p['strokes'][str(k)]
    def get(self,k):return self.p['assets'][str(k)]

def replay(p):return execute(Portable(p),p)
def export(path,p):
    data=encode(replay(p))
    p['sha256']=sha(data)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
    path.with_suffix('.json').write_text(json.dumps(p,ensure_ascii=False,indent=1)+'\n')
    print(path,p['sha256'])

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    req=ap.add_mutually_exclusive_group(required=True)
    req.add_argument('text',nargs='?')
    req.add_argument('--case',type=int)
    req.add_argument('--replay',type=Path)
    ap.add_argument('--group',choices=['contrast','fresh','focus'],default='focus')
    ap.add_argument('--seed',type=int,default=8139)
    ap.add_argument('--second',action='store_true')
    ap.add_argument('--method',choices=ARMS)
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--mix',type=float,help="Placement strength. 0 reproduces Bound and 1 reproduces Link.")
    ap.add_argument('--strength',type=float)
    ap.add_argument('--tone',choices=[*COLORS,'original'])
    ap.add_argument('--out',type=Path,default=Path('scene.png'))
    a=ap.parse_args()
    if a.out.suffix!='.png':ap.error('Use a PNG output')
    if a.replay:
        if a.method:ap.error('Replay keeps the original method. Use a case or text to compare methods.')
        p=json.loads(a.replay.read_text())
    else:
        if a.case is not None:
            rows=read('holdout' if a.group=='fresh' else a.group)
            if not 0<=a.case<len(rows):ap.error('Invalid case')
            a.text=rows[a.case]['text'];a.seed=rows[a.case]['seeds'][int(a.second)]
        if not 0<=a.seed<2**32 or not 0<len(a.text.strip())<=350:ap.error('Check seed or prompt length')
        e=Live() if a.method is None and a.case is None else (Space() if a.method=='space' else Scope(a.method or 'link'))
        p=embed(e,e.plan(a.text,a.seed))
    if a.mix is not None:
        if not 0<=a.mix<=1 or not p.get('operator'):ap.error('Use a Link scene with a learned relation and a mix from 0 to 1')
        mix(p,a.mix)
    if a.strength is not None or a.tone:
        if not 0<=a.layer<len(p['layers']):ap.error('No such layer')
        q=p['layers'][a.layer]
        if a.tone:q['tone']=None if a.tone=='original' else a.tone
        if a.strength is not None:
            if not 0<=a.strength<=1:ap.error('Use a strength between 0 and 1')
            q['strength']=a.strength
    if not any(q.get('word') for q in p['layers']):
        print('Warning. No explicit object recognized. Any foreground is a fallback guess.')
    print('Placement',p.get('operator'))
    for j,q in enumerate(p['layers']):
        print(j,q['kind'],q['donors'],q.get('scope'),q.get('evidence',{}))
    export(a.out,p)
if __name__=='__main__':main()