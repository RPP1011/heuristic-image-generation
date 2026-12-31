"""Generate or replay a scene. Inspect and revise layout independently of the foreground textures."""
import argparse,json,zipfile
from pathlib import Path
from gesture import Gesture,ARMS,draw,adjust,two_bone
from alloy import Alloy,encoded
from relay import engine,METHODS as ARMS
from drape import library
from framing import move
import base64
from stream import COLORS,encode
from plan import read,sha
from paintfield import INK
import numpy as np
def embed(e,p):
    for l in p['layers']:
        for item in l.get('figure',{}).get('patterns',[]):item['data']=library().pack(item)
    ids={i for l in p['layers'] if 'figure' not in l for i in l['donors']}
    images={i for l in p['layers'] if 'figure' not in l for i in l['images']}
    if p.get('backdrop'):
        import atmosphere
        atmosphere.embed(p)
        images.update(r['id'] for r in p['backdrop']['sources'])
    bank={r['image']:r for name in ['sources','extra_sources'] for r in read(name)}
    p['credits']=[bank[i] for i in sorted(images)]
    p['changes']='Surface sources aligned, mixed, deformed and composited. Procedural figures and scenery from COCO silhouette, keypoint and panoptic annotations.'
    p['license']='COCO and LVIS annotations CC BY 4.0. Adaptations CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/'
    if p.get('method71')!='vista':
        p['photos']={str(i):base64.b64encode(encoded(i)).decode() for i in sorted(ids)}
    if 'framing' in p:
        p['original']=[{k:q[k] for k in ('x','y','extent','figure') if k in q} for q in p['layers']]
    p['assets']={str(i):e.lib.get(i) for i in sorted(ids)}
    p['strokes']={str(i):e.lib.strokes(i) for i in sorted(ids)}
    p['parts']={str(i):e.lib.recipe(i) for i in sorted(ids)}
    return p

class Portable:
    def __init__(self,p):self.p=p
    def recipe(self,k):return self.p['parts'][str(k)]
    def strokes(self,k):return self.p['strokes'][str(k)]
    def get(self,k):return self.p['assets'][str(k)]

def bundle(p):
    # Geometry and silhouette evidence are small. Reuse the same photographic payload.
    variants={}
    for m in ARMS[1:]:
        q=engine(m).plan(p['text'],p['seed'])
        assert [l['donors'] for l in q['layers']]==[l['donors'] for l in p['layers']]
        for l in q['layers']:
            for s in l.get('figure',{}).get('patterns',[]):s['data']=library().pack(s)
        variants[m]=dict(layers=q['layers'],links86=q.get('links86',[]))
    p['variants']=variants
    return p

def switch(p,m):
    from copy import deepcopy
    q=deepcopy(p['variants'][m])
    p.update(q,method86=m)
    p.pop('original',None)
    return p

def replay(p):
    live=[j for j,r in enumerate(p['layers']) if not r.get('hidden83')]
    q=dict(p,layers=[p['layers'][j] for j in live])
    if p.get('operator',{}).get('order'):
        q['operator']=dict(p['operator'],order=[live.index(j) for j in p['operator']['order'] if j in live])
    v=p.get('backdrop',{})
    if v.get('joint'):
        from copy import deepcopy
        from pigment import style
        if not v['lit'] or q.get('plain84'):
            q['layers']=deepcopy(q['layers'])
            for l in q['layers']:l.get('figure',l).pop('light85',None)
        return style(draw(Portable(p),q),q)
    from atmosphere import grade
    return grade(draw(Portable(p),q),q)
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
    ap.add_argument('--group',choices=['fresh','natural','focus'],default='natural')
    ap.add_argument('--seed',type=int,default=8139)
    ap.add_argument('--second',action='store_true')
    ap.add_argument('--method',choices=ARMS)
    ap.add_argument('--toggle',action='store_true',help='Hide or reveal the selected prop, keeping all other decisions fixed')
    ap.add_argument('--toggle-repair',action='store_true',help='Switch the selected surface between its original and repaired texture')
    ap.add_argument('--reverse',action='store_true',help='Reflect the selected layout relation without resampling the scene')
    ap.add_argument('--surface',choices=['alloy','anchor','mean'],help='Surface synthesis algorithm for a selected prop')
    ap.add_argument('--shape-mix',type=float,help='Amount of A in the outline, from 0 to 1')
    ap.add_argument('--palette-mix',type=float,help='Amount of A in the palette, from 0 to 1')
    ap.add_argument('--style',choices=['nearest','blend','sculpt','atelier'])
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--place',nargs=3,type=float,metavar=('X','Y','EXTENT'))
    ap.add_argument('--reset-placement',action='store_true')
    ap.add_argument('--tip',nargs=3,metavar=('JOINT','X','Y'))
    ap.add_argument('--swap',nargs=2,metavar=('REGION','MATERIAL'))
    ap.add_argument('--horizon',type=float,help='Vertical shift, in fractions of canvas height')
    ap.add_argument('--scenery-from',type=Path,help='Use the baked scenery of a second portable program')
    ap.add_argument('--toggle-background',action='store_true',help='Switch between learned and procedural scenery')
    ap.add_argument('--toggle-light',action='store_true',help='Toggle the scene illumination pass')
    ap.add_argument('--night',action='store_true')
    ap.add_argument('--tone',choices=[*COLORS,'original'])
    ap.add_argument('--out',type=Path,default=Path('scene.png'))
    ap.add_argument('--fit',type=float,help='Interpolate between independent and observed positions (0 to 1)')
    ap.add_argument('--bundle',action='store_true',help='Store all five interaction programs with a fresh generation')
    ap.add_argument('--interaction',choices=ARMS[1:],help='Reset layers to an alternative in a bundled program')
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
        e=engine(a.method or 'relay')
        p=embed(e,e.plan(a.text,a.seed))
    if a.bundle:
        if a.replay or a.method=='ground':ap.error('Use --bundle with a new Folio or Relay-family program')
        bundle(p)
    if a.interaction:
        if 'variants' not in p:ap.error('Generate with --bundle to enable intervention replay')
        switch(p,a.interaction)
    if a.fit is not None:
        fit=p.get('backdrop',{}).get('fit')
        if not fit or not 0<=a.fit<=1:ap.error('Select a fitted scene and a value from 0 to 1')
        for l,x,y in zip(p['layers'],fit['before'],fit['after']):
            move(l,(1-a.fit)*np.array(x)+a.fit*np.array(y))
        fit['amount']=a.fit
    if a.scenery_from:
        src=json.loads(a.scenery_from.read_text())
        if not src.get('backdrop'):ap.error('Source has no learned background')
        p['backdrop']=src['backdrop']
        p['backdrop'].pop('placement',None)
        p['backdrop'].pop('fit',None)
        p['backdrop'].pop('slots',None)
        p['patches']=src['patches']
        for l in p['layers']:l.get('figure',l).pop('light85',None)
        p['credits']=list({r['image']:r for r in p['credits']+src['credits']}.values())
        p['plain84']=False
    if a.toggle_background or a.toggle_light:
        if not p.get('backdrop'):ap.error('This scene has no learned background')
        if a.toggle_background:p['plain84']=not p.get('plain84',False)
        if a.toggle_light:p['backdrop']['lit']=not p['backdrop']['lit']
    if p.get('backdrop') and not p.get('plain84'):
        if a.swap:ap.error('Switch to the procedural background for material swaps')
        if a.horizon is not None:
            if not -.5<=a.horizon<=.5:ap.error('Use a shift in [-.5,.5]')
            p['backdrop']['horizon']=float(np.clip(p['backdrop']['horizon']+a.horizon,.12,.88))
            a.horizon=None
    if a.toggle or a.toggle_repair:
        if not 0<=a.layer<len(p['layers']):ap.error('No such layer')
        q=p['layers'][a.layer]
        if 'figure' in q:ap.error('Select an object layer')
        if a.toggle:q['hidden83']=not q.get('hidden83')
        if a.toggle_repair:
            if 'mend' in q:q['disabled83']=q.pop('mend')
            elif 'disabled83' in q:q['mend']=q.pop('disabled83')
            else:ap.error('No neighboring mask for this example')
    if a.reset_placement:
        if 'original' not in p:ap.error('No alternate layout in this program')
        for q,r in zip(p['layers'],p['original']):q.update(r)
        p['framing']['restored']=True
    if a.place:
        if not 0<=a.layer<len(p['layers']):ap.error('Choose a valid layer')
        if not all(0<=x<=1 for x in a.place) or a.place[2]<.04:ap.error('Use normalized coordinates and size in [.04,1]')
        move(p['layers'][a.layer],a.place)
        p.setdefault('placements',[]).append([a.layer,*a.place])
    if a.reverse:
        edge=p.get('changes81',{}).get('edge')
        if not edge:ap.error('No spatial relation to reverse')
        for i in [edge['a'],edge['b']]:
            q=p['layers'][i];xyz=[q['x'],q['y'],q['extent']]
            xyz[edge['axis']]=1-xyz[edge['axis']]
            move(q,xyz)
        p['reversed81']=not p.get('reversed81',False)
    if a.surface or a.palette_mix is not None or a.shape_mix is not None:
        if not 0<=a.layer<len(p['layers']):ap.error('Choose a valid layer')
        q=p['layers'][a.layer]
        if 'fusion' not in q:ap.error('Select an object with --layer')
        if a.surface:q['fusion']['rule']=a.surface
        for value,name in [(a.shape_mix,'shape'),(a.palette_mix,'share')]:
            if value is not None:
                if not 0<=value<=1:ap.error('Use a mixture in [0,1]')
                q['fusion'][name]=value
    if a.style:
        actors=[l['figure'] for l in p['layers'] if 'figure' in l]
        if not actors or not all('patterns' in r for r in actors):ap.error('Select a scene with learned figure patterns')
        for r in actors:r['style80']=a.style
        p['method80']=a.style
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
    if p.get('links86'):print('Interactions',p['links86'])
    if p.get('backdrop',{}).get('slots'):print('Transferred slots',p['backdrop']['slots'])
    if p.get('backdrop'):print('Background',[(q['id'],q['matched']) for q in p['backdrop']['sources']])
    elif p.get('field'):print(p['field']['labels'])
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
        if 'selection' in q:print('Support',q['selection'])
        if r and 'action' in r:print('Pose',r['action'])
    print('Operations',p['changes81'],p['binding'])
    export(a.out,p)
if __name__=='__main__':main()