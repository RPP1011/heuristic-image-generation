"""Generate or replay a scene. Edit the backdrop independently of the foreground."""
import argparse,json,zipfile
from pathlib import Path
from gesture import Gesture,ARMS,draw,adjust,two_bone
from alloy import Alloy,encoded
from glaze import Glaze,METHODS as ARMS,compose,index,scan,layout,RGB,features,swatch,model,path as trace_path
import base64
from stream import COLORS,encode
from plan import read,sha
from paintfield import INK
import numpy as np
def embed(e,p):
    ids={i for l in p['layers'] if 'figure' not in l for i in l['donors']}
    images={i for l in p['layers'] if 'figure' not in l for i in l['images']}
    bank={r['image']:r for name in ['sources','extra_sources'] for r in read(name)}
    p['credits']=[bank[i] for i in sorted(images)]
    p['changes']='Surface sources aligned, mixed, deformed and composited. Fluent Emoji materials are deformed, recolored and shaded. Procedural figures and scenery from COCO keypoint and panoptic annotations.'
    p['license']='COCO and LVIS annotations CC BY 4.0. Adaptations CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/'
    p['fluent']=Path('FLUENT-LICENSE.txt').read_text()
    if p.get('method71')!='vista':
        p['photos']={str(i):base64.b64encode(encoded(i)).decode() for i in sorted(ids)}
    p['assets']={str(i):e.lib.get(i) for i in sorted(ids)}
    p['strokes']={str(i):e.lib.strokes(i) for i in sorted(ids)}
    p['parts']={str(i):e.lib.recipe(i) for i in sorted(ids)}
    return p

class Portable:
    def __init__(self,p):self.p=p
    def recipe(self,k):return self.p['parts'][str(k)]
    def strokes(self,k):return self.p['strokes'][str(k)]
    def get(self,k):return self.p['assets'][str(k)]

def replay(p):return compose(p,Portable(p))
def export(path,p):
    data=encode(replay(p))
    p['sha256']=sha(data)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
    path.with_suffix('.json').write_text(json.dumps(p,ensure_ascii=False,indent=1)+'\n')
    print(path,p['sha256'])

def illustration(text,seed,setting):
    """Lightweight path. The benchmark uses the full planner."""
    hits=scan(text)
    rng=np.random.default_rng(seed+7521)
    layers=[]
    for h in hits:
        for _ in range(h['count']):
            layers.append(dict(h,kind=h['material'],images=[],donors=[],gain=1.,
                  mirror=bool(rng.integers(2)),control=rng.uniform(-3.6,3.6,(4,4,2)).round(4).tolist()))
    if not layers:raise ValueError('No match. List available phrases with --vocab.')
    return dict(text=text,seed=seed,setting=setting,night=False,method75='illustration',active=True,
        scan=hits,layers=layout(text,layers[:6],seed),credits=[],fluent=Path('FLUENT-LICENSE.txt').read_text())

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    req=ap.add_mutually_exclusive_group(required=True)
    req.add_argument('text',nargs='?')
    req.add_argument('--case',type=int)
    req.add_argument('--replay',type=Path)
    req.add_argument('--vocab',action='store_true')
    ap.add_argument('--method',choices=[*ARMS,'illustration'],default='glaze')
    ap.add_argument('--setting',default='paper',choices=['paper','coast','field','snow','sky'])
    ap.add_argument('--group',choices=['fresh','natural'],default='natural')
    ap.add_argument('--seed',type=int,default=8139)
    ap.add_argument('--second',action='store_true')
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--gain',type=float)
    ap.add_argument('--warp',type=float)
    ap.add_argument('--tone',choices=[*RGB,'original'])
    ap.add_argument('--replace')
    ap.add_argument('--trace',nargs=2,type=int,metavar=('X','Y'))
    ap.add_argument('--out',type=Path,default=Path('scene.png'))
    a=ap.parse_args()
    if a.vocab:
        from glaze import vocab
        for word,(name,via) in sorted(vocab().items()):print(word,'->',name,via)
        return
    if a.out.suffix!='.png':ap.error('Use a PNG output')
    if a.replay:p=json.loads(a.replay.read_text())
    else:
        if a.case is not None:
            rows=read('holdout' if a.group=='fresh' else a.group)
            if not 0<=a.case<len(rows):ap.error('Invalid case')
            a.text=rows[a.case]['text'];a.seed=rows[a.case]['seeds'][int(a.second)]
        if not 0<=a.seed<2**32 or not 0<len(a.text.strip())<=350:ap.error('Check seed or prompt length')
        if a.method=='illustration':
            try:p=illustration(a.text,a.seed,a.setting)
            except ValueError as exc:ap.error(str(exc))
        else:
            e=Glaze(a.method)
            p=embed(e,e.plan(a.text,a.seed))
    if any(v is not None for v in [a.tone,a.warp,a.gain,a.trace,a.replace]):
        if not 0<=a.layer<len(p['layers']):ap.error('No such layer')
        q=p['layers'][a.layer]
        if 'material' not in q:ap.error('Choose a Fluent material layer')
        if a.replace:
            if a.replace not in index():ap.error('Use the full material name in --vocab')
            q['kind']=q['material']=a.replace
        if a.tone:q['tone']=None if a.tone=='original' else a.tone
        if a.gain is not None:
            if not 0<=a.gain<=3:ap.error('Gain must be between 0 and 3')
            q['gain']=a.gain
        if a.warp is not None:
            if not 0<=a.warp<=3:ap.error('Warp multiplier must be between 0 and 3')
            q['control']=(a.warp*np.array(q['control'])).clip(-15,15).round(4).tolist()
        if a.trace:
            name=q['material'];x,y=a.trace
            if min(x,y)<0 or max(x,y)>=144:ap.error('Use material coordinates 0..143')
            tile=swatch(name)
            if not tile[y,x,3]:ap.error('Transparent pixel')
            trace_path(features(tile)[y,x],model(index()[name]['group'])[0])
    for i,l in enumerate(p['layers']):
        print(i,l['word'],'->',l['kind'],l.get('via','Joint'),l.get('tone'),l.get('gain'))
    export(a.out,p)
if __name__=='__main__':main()
