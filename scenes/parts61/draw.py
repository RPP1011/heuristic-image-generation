"""Draw, replay and replace individual tonal regions with no source photos."""
import argparse
from parts import *
from plan import read,sha

def embed(e,p):
    ids={i for l in p['layers'] for i in l['donors']}
    images={i for l in p['layers'] for i in l['images']}
    bank={r['image']:r for name in ['sources','extra_sources'] for r in read(name)}
    p['credits']=[bank[i] for i in sorted(images)]
    p['changes']='Traced, split, remapped by region, shaded, tinted and composited.'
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

def replay(p):
    return Painter.render(PortableEngine(p),p)

class PortableEngine:
    def __init__(self,p):self.lib=Portable(p)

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
    ap.add_argument('--group',choices=['fresh','focus','natural'],default='focus')
    ap.add_argument('--seed',type=int,default=8139)
    ap.add_argument('--second',action='store_true')
    ap.add_argument('--method',choices=ARMS)
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--part',type=int,choices=range(4))
    ap.add_argument('--from-part',choices=['keep','plain','0','1','2','3'])
    ap.add_argument('--tone',choices=[*COLORS,'original'])
    ap.add_argument('--out',type=Path,default=Path('scene.png'))
    a=ap.parse_args()
    if a.out.suffix!='.png':ap.error('Use a PNG output')
    if a.replay:
        p=json.loads(a.replay.read_text())
        if a.method:
            p['policy']=a.method
            for l in p['layers']:l.pop('override',None);l.pop('take',None)
    else:
        if a.case is not None:
            rows=read('holdout' if a.group=='fresh' else a.group)
            if not 0<=a.case<len(rows):ap.error('Invalid case')
            a.text=rows[a.case]['text'];a.seed=rows[a.case]['seeds'][int(a.second)]
        if not 0<=a.seed<2**32 or not 0<len(a.text.strip())<=350:ap.error('Check seed or prompt length')
        e=Painter(a.method or 'learned')
        p=embed(e,e.plan(a.text,a.seed))
    if (a.part is None)!=(a.from_part is None):ap.error('Specify both --part and --from-part')
    if a.part is not None or a.tone:
        if not 0<=a.layer<len(p['layers']):ap.error('No such layer')
        q=p['layers'][a.layer]
        if a.tone:q['tone']=None if a.tone=='original' else a.tone
        if a.part is not None:
            q['take']=assignment(q,q.get('override',p['policy']))
            q['take'][a.part]=['plain','keep','0','1','2','3'].index(a.from_part)-2
            q['override']='custom'
    for j,q in enumerate(p['layers']):
        print(j,q['kind'],q['donors'],'mapping',assignment(q,q.get('override',p['policy'])))
    export(a.out,p)
if __name__=='__main__':main()