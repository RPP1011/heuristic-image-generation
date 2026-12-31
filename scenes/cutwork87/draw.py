"""Draw a new scene, inspect an individual program or apply edits from the browser."""
from pathlib import Path
import argparse,json,base64
from arrange import arrange,ARMS
from paint import render,encode,bank
from plan import read,sha
from parse import COLORS
from back import embed

def bundle(p):
    embed(p)
    p['pieces']={f'{i}.{ext}':base64.b64encode(bank().read(f'{i}.{ext}')).decode() for i in p['sources'] for ext in ('webp','png')}
    ids=set(p['sources'])|{q['id'] for q in p['backdrop']['sources']}
    credits={q['image']:q for q in read('sources')+read('extra_sources')}
    p['credits']=[credits[i] for i in sorted(ids)]
    return p
def export(p,out):
    b=encode(render(p))
    p['sha']=sha(b)
    out.write_bytes(b);out.with_suffix('.json').write_text(json.dumps(p,indent=1)+'\n')
    print(out,p['sha'])
def place(l,x,y,d):
    w,h=l['rect'][2:]
    if not .025<=d<=1:raise ValueError('Use an extent between .025 and 1')
    hw,hh=w*d/(2*max(w,h)),h*d/(2*max(w,h))
    l.update(x=max(hw,min(1-hw,x)),y=max(hh,min(1-hh,y)),extent=d)
def edit(p,changes):
    if changes['source']!=p['sha'] or len(changes['layers'])!=len(p['layers']):raise ValueError('Use the matching original program')
    for a,b in zip(p['layers'],changes['layers']):
        place(a,*[float(b[k]) for k in ('x','y','extent')])
        a['depth']=float(b['depth']);a['hidden']=bool(b['hidden'])
    return p
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('text',nargs='?')
    g.add_argument('--replay',type=Path)
    ap.add_argument('--seed',type=int,default=2313)
    ap.add_argument('--method',choices=ARMS)
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--place',nargs=3,type=float,metavar=('X','Y','EXTENT'))
    ap.add_argument('--front',action='store_true')
    ap.add_argument('--toggle',action='store_true')
    ap.add_argument('--tone',choices=[*COLORS,'original'])
    ap.add_argument('--edit',type=Path)
    ap.add_argument('--out',type=Path,default=Path('scene.png'))
    a=ap.parse_args()
    if a.out.suffix!='.png':ap.error('Choose a PNG filename')
    if a.replay:
        p=json.loads(a.replay.read_text())
        if sha(encode(render(p)))!=p['sha']:ap.error('Replay did not match. Check package versions and the program hash.')
        if a.method:
            if 'unfiltered' in (a.method,p['method']):ap.error('Unfiltered requires a new donor search')
            p=arrange(p,a.method)
    else:
        if not a.text.strip() or len(a.text)>350 or not 0<=a.seed<2**32:ap.error('Check prompt or seed')
        from trial import draw
        p=bundle(draw(a.text,a.seed,a.method or 'cutwork'))
    if a.edit:edit(p,json.loads(a.edit.read_text()))
    if a.place or a.tone or a.toggle or a.front:
        if not 0<=a.layer<len(p['layers']):ap.error('Unknown layer number')
        t=p['layers'][a.layer]
        if a.place:place(t,*a.place)
        if a.tone:t['tone']=None if a.tone=='original' else a.tone
        if a.front:t['depth']=max(v['depth'] for v in p['layers'])+.1
        if a.toggle:t['hidden']=not t.get('hidden',False)
    print('Scene',p['text'],p['seed'],p['method'])
    for j,l in enumerate(p['layers']):print(j,l['kind'],l['source'],l['matched'],l['x'],l['y'],l['extent'],l['depth'])
    print('Scenery',[v['id'] for v in p['backdrop']['sources']])
    export(p,a.out)
if __name__=='__main__':main()
