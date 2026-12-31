"""Generate a scene or edit a portable program. No raster bank is opened."""
import argparse
from relief import *
from pathlib import Path
from plan import read,sha

def embed(e,p):
    ids={i for l in p['layers'] for i in l['donors']}
    images={i for l in p['layers'] for i in l['images']}
    bank={r['image']:r for name in ['sources','extra_sources'] for r in read(name)}
    p['credits']=[bank[i] for i in sorted(images)]
    p['changes']='Traced, simplified, shaded, deformed and composited.'
    p['license']='COCO and LVIS annotations CC BY 4.0. Adaptations CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/'
    p['assets']={str(i):e.lib.get(i) for i in sorted(ids)}
    if p['policy']=='etch':p['strokes']={str(l['donors'][0]):e.lib.strokes(l['donors'][0]) for l in p['layers']}
    return p

class Portable:
    def __init__(self,p):self.assets=p['assets'];self.ink=p.get('strokes',{})
    def strokes(self,i):return self.ink[str(i)]
    def get(self,i):return self.assets[str(i)]

def replay(p):
    lib=Portable(p)
    painter=paint
    if p['policy']=='etch':
        from etch import etch_paint
        painter=etch_paint
    return render(None,p,p['policy'],paint_object=lambda db,q,ink,style:painter(lib,q,style))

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
    ap.add_argument('--method',choices=METHODS+('etch',))
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--tone',choices=[*COLORS,'original'])
    ap.add_argument('--warp',type=float)
    ap.add_argument('--grain',type=float)
    ap.add_argument('--ink',type=float)
    ap.add_argument('--light',type=float)
    ap.add_argument('--out',type=Path,default=Path('scene.png'))
    a=ap.parse_args()
    if a.out.suffix!='.png':ap.error('Use a PNG output')
    if a.replay:
        p=json.loads(a.replay.read_text())
        if a.method=='etch' and 'strokes' not in p:ap.error('Program has no strokes')
        if a.method:p['policy']=a.method
    else:
        if a.case is not None:
            rows=read('holdout' if a.group=='fresh' else a.group)
            if not 0<=a.case<len(rows):ap.error('Invalid case')
            a.text=rows[a.case]['text'];a.seed=rows[a.case]['seeds'][int(a.second)]
        if not 0<=a.seed<2**32 or not 0<len(a.text.strip())<=350:ap.error('Check seed or prompt length')
        if a.method=='etch':
            from etch import Etcher
            e=Etcher()
        else:e=Engine(a.method or 'relief')
        p=embed(e,e.plan(a.text,a.seed))
    for field,limit in [('ink',2),('tone',None),('grain',3),('warp',1),('light',3)]:
        value=getattr(a,field)
        if value is None:continue
        if not 0<=a.layer<len(p['layers']):ap.error('No such layer')
        if limit and not 0<=value<=limit:ap.error(f'{field} must be in [0, {limit}]')
        if field=='ink' and p['policy']!='etch':ap.error('Ink requires etch')
        if field=='warp' and p['policy']!='relief':ap.error('Warp requires relief')
        p['layers'][a.layer][field]=None if value=='original' else value
    print([(l['kind'],l['tone']) for l in p['layers']])
    export(a.out,p)
if __name__=='__main__':main()