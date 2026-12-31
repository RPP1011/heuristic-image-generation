"""Generate or replay a scene. Move a projected limb end with a length constraint."""
import argparse,json,zipfile
from pathlib import Path
from gesture import Gesture,ARMS,draw,adjust,two_bone
from bundle import Bundle
from aspect import Aspect
from stream import COLORS,encode
from plan import read,sha
import numpy as np
ARMS=(*ARMS,'bundle','aspect')
def engine(method):
    return Aspect() if method=='aspect' else Bundle() if method=='bundle' else Gesture(method)
def embed(e,p):
    ids={i for l in p['layers'] if 'figure' not in l for i in l['donors']}
    images={i for l in p['layers'] if 'figure' not in l for i in l['images']}
    bank={r['image']:r for name in ['sources','extra_sources'] for r in read(name)}
    p['credits']=[bank[i] for i in sorted(images)]
    p['changes']='Object drawings traced, deformed and composited. Procedural figures from COCO keypoint annotations.'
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

def replay(p):return draw(Portable(p),p)
def export(path,p):
    data=encode(replay(p))
    p['sha256']=sha(data)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
    path.with_suffix('.json').write_text(json.dumps(p,ensure_ascii=False,indent=1)+'\n')
    print(path,p['sha256'])

def edit_limb(r,name,x,y):
    if not (0<=x<=1024 and 0<=y<=1024):raise ValueError('Target must be on the canvas')
    a,b,c={'wrist0':(1,3,5),'wrist1':(2,4,6),'ankle0':(7,9,11),'ankle1':(8,10,12)}[name]
    xy=np.array(r['xy'])
    xy[b],xy[c]=two_bone(xy[a],xy[b],xy[c],np.array([x,y]))
    r['xy']=xy.round(5).tolist()
    r.setdefault('edits',[]).append([name,x,y])
    # A free edit supersedes the single automatic constraint.
    r.pop('ik',None)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    req=ap.add_mutually_exclusive_group(required=True)
    req.add_argument('text',nargs='?')
    req.add_argument('--case',type=int)
    req.add_argument('--replay',type=Path)
    ap.add_argument('--group',choices=['fresh','natural'],default='natural')
    ap.add_argument('--seed',type=int,default=8139)
    ap.add_argument('--second',action='store_true')
    ap.add_argument('--method',choices=ARMS)
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--tip',nargs=3,metavar=('JOINT','X','Y'))
    ap.add_argument('--contact',type=float)
    ap.add_argument('--tone',choices=[*COLORS,'original'])
    ap.add_argument('--out',type=Path,default=Path('scene.png'))
    a=ap.parse_args()
    if a.out.suffix!='.png':ap.error('Use a PNG output')
    if a.replay:
        if a.method:ap.error('Replay uses the embedded method')
        p=json.loads(a.replay.read_text())
    else:
        if a.case is not None:
            rows=read('holdout' if a.group=='fresh' else a.group)
            if not 0<=a.case<len(rows):ap.error('Invalid case')
            a.text=rows[a.case]['text'];a.seed=rows[a.case]['seeds'][int(a.second)]
        if not 0<=a.seed<2**32 or not 0<len(a.text.strip())<=350:ap.error('Check seed or prompt length')
        e=engine(a.method or 'gesture')
        p=embed(e,e.plan(a.text,a.seed))
    if a.tip or a.contact is not None or a.tone:
        if not 0<=a.layer<len(p['layers']):ap.error('No such layer')
        q=p['layers'][a.layer]
        r=q.get('figure')
        if a.tone:
            if r:
                if a.tone=='original':ap.error('Choose an explicit shirt color')
                r['palette']['shirt']=COLORS[a.tone]
            q['tone']=None if a.tone=='original' else a.tone
        if a.tip or a.contact is not None:
            if not r:ap.error('Select an articulated person with --layer')
            if a.contact is not None:
                if not 0<=a.contact<=1 or 'ik' not in r:ap.error('Need an automatic limb constraint and a strength from zero to one')
                adjust(r,a.contact)
            if a.tip:
                try:edit_limb(r,a.tip[0],float(a.tip[1]),float(a.tip[2]))
                except (KeyError,ValueError):ap.error('Use wrist0, wrist1, ankle0 or ankle1 followed by image X and Y')
    for j,q in enumerate(p['layers']):
        r=q.get('figure')
        print(j,q['kind'],r['matches'] if r else q['donors'],r.get('constraint') if r else '')
    export(a.out,p)
if __name__=='__main__':main()