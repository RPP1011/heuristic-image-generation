"""Generate or replay a scene. Edit the backdrop independently of the foreground."""
import argparse,json,zipfile
from pathlib import Path
from gesture import Gesture,ARMS,draw,adjust,two_bone
from alloy import encoded
from grip import Grip,METHODS as ARMS,apply,restore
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
    p['changes']='Surface sources aligned, mixed, deformed and composited. Procedural figures and scenery from COCO keypoint and panoptic annotations.'
    p['license']='COCO and LVIS annotations CC BY 4.0. Adaptations CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/'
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
    ap.add_argument('--shape',type=float,help='Silhouette weight of source A')
    ap.add_argument('--share',type=float,help='Color and gradient ownership of A')
    ap.add_argument('--surface',choices=['solo','mean','alloy'])
    ap.add_argument('--depth',action='store_true',help='Minimize relative occlusion of 2 to 6 ordinary objects')
    ap.add_argument('--attach',choices=['hand','foot','seat','none','auto'])
    ap.add_argument('--side',type=int,choices=[0,1])
    ap.add_argument('--prop',type=int)
    ap.add_argument('--actor',type=int)
    ap.add_argument('--offset',type=float,default=0.)
    ap.add_argument('--reframe',action='store_true')
    ap.add_argument('--tip',nargs=3,metavar=('JOINT','X','Y'))
    ap.add_argument('--swap',nargs=2,metavar=('REGION','MATERIAL'))
    ap.add_argument('--horizon',type=float,help='Vertical shift, in fractions of canvas height')
    ap.add_argument('--night',action='store_true')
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
        e=Grip(a.method or 'grip')
        p=embed(e,e.plan(a.text,a.seed))
    if not -.9<=a.offset<=.9:ap.error('Choose an offset in [-.9,.9]')
    if a.attach=='none':restore(p)
    elif a.attach or a.reframe or a.side is not None or a.prop is not None or a.actor is not None or a.offset:
        if a.attach=='seat' and a.side:ap.error('The hip midpoint has just one position')
        forced=a.attach if a.attach in ['hand','foot','seat'] else None
        try:apply(Portable(p),p,'framed' if a.reframe else 'grip',forced,a.actor,a.prop,a.side,a.offset)
        except ValueError as err:ap.error(str(err))
        if not p.get('grip'):ap.error('No matching contact. Check layer indices or specify a landmark.')
    if p.get('grip'):
        op=p['grip']
        print('Contact',op['role'],op['side'],'prop',op['object'],'actor',op['actor'])
    if a.surface or a.shape is not None or a.share is not None:
        if not 0<=a.layer<len(p['layers']):ap.error('Choose a valid layer')
        spec=p['layers'][a.layer].get('fusion')
        if not spec:ap.error('Choose an object with two registered surfaces')
        if a.surface:spec['rule']=a.surface
        for k,t in [('shape',a.shape),('share',a.share)]:
            if t is None:continue
            if not 0<=t<=1:ap.error('Choose weights in [0,1]')
            spec[k]=t
    if a.night:p['night']=True
    if a.swap or a.horizon is not None:
        if not p.get('field'):ap.error('No editable scenery in this program')
        f=p['field']
        if a.swap:
            src,dst=a.swap
            ids=[i for i,w in f['labels'].items() if w.split('-')[0]==src]
            if not ids or dst not in INK:ap.error(f"Choose a region from {f['labels']} and a material from {list(INK)}")
            for i in ids:f['materials'][i]=INK[dst]
        if a.horizon is not None:
            if not -.5<=a.horizon<=.5:ap.error('Use a shift between -0.5 and 0.5')
            g=np.array(f['grid'])
            f['grid']=g[np.clip(np.arange(len(g))-round(a.horizon*len(g)),0,len(g)-1)].tolist()
        f.setdefault('edits',[]).append(dict(swap=a.swap,horizon=a.horizon))
    if p.get('field'):print(p['field']['labels'])
    if a.tip or a.tone:
        if not 0<=a.layer<len(p['layers']):ap.error('No such layer')
        q=p['layers'][a.layer]
        r=q.get('figure')
        if a.tone:
            if r:
                if a.tone=='original':ap.error('Choose an explicit shirt color')
                r['palette']['shirt']=COLORS[a.tone]
            q['tone']=None if a.tone=='original' else a.tone
        if a.tip:
            if not r:ap.error('Select an articulated person with --layer')
            try:edit_limb(r,a.tip[0],float(a.tip[1]),float(a.tip[2]))
            except (KeyError,ValueError):ap.error('Use wrist0, wrist1, ankle0 or ankle1 followed by image X and Y')
    for j,q in enumerate(p['layers']):
        r=q.get('figure')
        print(j,q['kind'],r['matches'] if r else q['donors'],r.get('constraint') if r else '')
    if a.depth:
        from depth import arrange_depth
        arrange_depth(Portable(p),p)
        if 'depth' not in p:ap.error('Depth requires two to six visible non-articulated objects')
        print('Back to front',p['depth']['end'])
    export(a.out,p)
if __name__=='__main__':main()