"""Draw a new scene, inspect an individual program or splice two patch programs."""
from pathlib import Path
import argparse,json,base64
from arrange import arrange,ARMS
from paint import render,encode,bank
from plan import read,sha
from parse import COLORS
from back import embed

def bundle(p):
    if p.get("backdrop"):embed(p)
    sources=sorted(set(p['sources'])|{n['source'] for a in p['layers'] for n in a.get('neighbors',[])})
    p['pieces']={f'{i}.{ext}':base64.b64encode(bank().read(f'{i}.{ext}')).decode() for i in sources for ext in ('webp','png')}
    ids=set(sources)|{q['id'] for q in (p.get('backdrop') or {}).get('sources',[])}
    if p.get('atlas'):
        from atlas import bank as tile_bank
        tiles=[r['id'] for r in p['atlas']['sources']]
        ids.update(tiles)
        p['tiles']={k:base64.b64encode(tile_bank().read(k)).decode() for k in [str(i)+'.webp' for i in tiles]}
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
def splice(p,other,role):
    if not p.get('atlas') or not other.get('atlas'):raise ValueError('Both programs must use patches')
    if sha(encode(render(other)))!=other['sha']:raise ValueError('Mismatched donor')
    for j,r in enumerate(p['atlas']['sources']):
        if r['role']!=role:continue
        q=other['atlas']['sources'][j];i=q['id']
        assert q['dest']==r['dest'] and q['role']==r['role']
        if i in [z['id'] for z in p['atlas']['sources']]:raise ValueError('Duplicate donor, choose another program')
        p['atlas']['sources'][j]=dict(q,from_prompt=other['text'])
        key=str(i)+'.webp'
        p['tiles'][key]=other['tiles'][key]
        p['tiles'].pop(str(r['id'])+'.webp')
        if not any(c['image']==i for c in p['credits']):
            p['credits'].extend(c for c in other['credits'] if c['image']==i)
        return
    raise ValueError(role)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    g=ap.add_mutually_exclusive_group(required=True)
    g.add_argument('text',nargs='?')
    g.add_argument('--replay',type=Path)
    ap.add_argument('--seed',type=int,default=2313)
    ap.add_argument('--method',choices=ARMS)
    ap.add_argument('--splice',type=Path)
    ap.add_argument('--role',choices=['core','left','right','sky','ground'],default='core')
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--place',nargs=3,type=float,metavar=('X','Y','EXTENT'))
    ap.add_argument('--front',action='store_true')
    ap.add_argument('--toggle',action='store_true')
    ap.add_argument('--tone',choices=[*COLORS,'original'])
    ap.add_argument('--out',type=Path,default=Path('scene.png'))
    a=ap.parse_args()
    if a.out.suffix!='.png':ap.error('Choose a PNG filename')
    if a.replay:
        p=json.loads(a.replay.read_text())
        if sha(encode(render(p)))!=p['sha']:ap.error('Replay did not match. Check package versions and the program hash.')
        if a.method:ap.error('Specify method when generating from text')
    else:
        if not a.text.strip() or len(a.text)>350 or not 0<=a.seed<2**32:ap.error('Check prompt or seed')
        from trial import draw
        p=bundle(draw(a.text,a.seed,a.method or 'atlas'))
    if a.splice:splice(p,json.loads(a.splice.read_text()),a.role)
    if a.place or a.tone or a.toggle or a.front:
        if not 0<=a.layer<len(p['layers']):ap.error('Unknown layer number')
        t=p['layers'][a.layer]
        if a.place:place(t,*a.place)
        if a.tone:t['tone']=None if a.tone=='original' else a.tone
        if a.front:t['depth']=max(v['depth'] for v in p['layers'])+.1
        if a.toggle:t['hidden']=not t.get('hidden',False)
    print('Scene',p['text'],p['seed'],p['method'])
    for j,l in enumerate(p['layers']):print(j,l['kind'],l['source'],l['matched'],l['x'],l['y'],l['extent'],l['depth'])
    if p.get('backdrop'):print('Scenery',[v['id'] for v in p['backdrop']['sources']])
    if p.get('atlas'):
        print('Terms',p['atlas']['known'],'Unseen',p['atlas']['unseen'])
        for s in p['atlas']['sources']:print(s['role'],s['id'],s['matched'],s['visual'])
    export(p,a.out)
if __name__=='__main__':main()
