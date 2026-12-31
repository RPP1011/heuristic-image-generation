"""Generate or replay a scene. Edit the backdrop independently of the foreground."""
import argparse,json,zipfile
from pathlib import Path
from gesture import Gesture,ARMS,draw,adjust,two_bone
from tessera import Tessera,METHODS,record
ARMS=METHODS[2:]
import base64
from stream import COLORS,encode
from plan import read,sha
from paintfield import INK
import numpy as np
def embed(e,p):
    trees=[q['tree'] for q in p['layers'] if 'tree' in q]
    images={i for t in trees for i in t['images']}
    bank={r['image']:r for name in ['sources','extra_sources'] for r in read(name)}
    p['credits']=[bank[i] for i in sorted(images)]
    p['changes']='Registered shape and color statistics sampled regionally and composited. Procedural figures and scenery from COCO keypoint and panoptic annotations.'
    p['license']='COCO and LVIS annotations CC BY 4.0. Adaptations CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/'
    p['models']={q['tree']['key']:base64.b64encode(record(e.lib,q)).decode() for q in p['layers'] if 'tree' in q}
    return p

class Portable:
    def __init__(self,p):self.p=p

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
    ap.add_argument('--axis',action='append',nargs=2,default=[],metavar=('INDEX','VALUE'),
                    help='Set the root (0) or a learned region (1 to 4), repeatable')
    ap.add_argument('--channel',choices=['shape','color','both'],default='both')
    ap.add_argument('--depth',action='store_true',help='Minimize relative occlusion of 2 to 6 ordinary objects')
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
        e=Tessera(a.method or 'tessera')
        p=embed(e,e.plan(a.text,a.seed))
    if a.axis:
        if not 0<=a.layer<len(p['layers']):ap.error('Choose a valid layer')
        t=p['layers'][a.layer].get('tree')
        if not t:ap.error('Choose a non-figure layer')
        for index,value in a.axis:
            i=int(index);v=float(value)
            if not 0<=i<len(t['shape']) or not -3<=v<=3:ap.error('Unavailable control or value outside [-3,3]')
            for c in ['shape','color']:
                if a.channel in ('both',c):t[c][i]=v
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
        print(j,q['kind'],r['matches'] if r else q['tree']['shape'],r.get('constraint') if r else q['tree']['boxes'])
    if a.depth:
        from depth import arrange_depth
        arrange_depth(Portable(p),p)
        if 'depth' not in p:ap.error('Depth requires two to six visible non-articulated objects')
        print('Back to front',p['depth']['end'])
    export(a.out,p)
if __name__=='__main__':main()