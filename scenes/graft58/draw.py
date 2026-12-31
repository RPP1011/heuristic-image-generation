"""Draw a new caption or replay and edit an existing Graft program offline."""
from graft import *
from slot import Local
def load_engine(method):return Local() if method=='local' else Engine(method)
from mathops import encode
import argparse
def save_scene(path,p,picture):
    ids={q['source'] for q in p['layers'] if 'source' in q}
    ids.update(i for q in p['layers'] for i in q.get('images',[]))
    bank={r['image']:r for name in ['sources','extra_sources','wardrobe'] for r in read(name)}
    p['credits']=[bank[i] for i in sorted(ids)]
    p['changes']='Cropped, registered, masked, mixed, warped, tinted and composited.'
    p['license']='COCO and LVIS annotations CC BY 4.0. Adapted photography CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/'
    raw=encode(picture)
    p['sha256']=sha(raw)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw)
    path.with_suffix('.json').write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n')
    print(path,p['sha256'])
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    req=parser.add_mutually_exclusive_group(required=True)
    req.add_argument('text',nargs='?')
    req.add_argument('--case',type=int)
    req.add_argument('--region',type=int,help='Render an anonymous region group by its training ID')
    req.add_argument('--replay',type=Path)
    parser.add_argument('--set',choices=['focus','natural','fresh'],default='focus')
    parser.add_argument('--seed',type=int,default=8139)
    parser.add_argument('--second',action='store_true')
    parser.add_argument('--engine',choices=ENGINES+['local'],default='graft')
    parser.add_argument('--layer',type=int,default=0)
    parser.add_argument('--tone',choices=[*COLORS,'original'])
    parser.add_argument('--out',type=Path,default=Path('scene.png'))
    a=parser.parse_args()
    if a.out.suffix!='.png':parser.error('Use a PNG filename')
    if a.region is not None:
        engine=Engine('named')
        name='region'+str(a.region)
        if name not in engine.atlas.extra.db:parser.error('Unavailable group')
        if not 0<=a.seed<2**32:parser.error('Use a uint32 seed')
        p=prepare(engine.ext,engine.atlas,name,a.seed)
        p.update(active=False,policy='named',engine='straight',links=[])
    elif a.replay:
        p=json.loads(a.replay.read_text())
        engine=load_engine(p['policy'])
    else:
        if a.case is not None:
            rows=read('holdout' if a.set=='fresh' else a.set)
            if not 0<=a.case<len(rows):parser.error('Invalid prompt number')
            a.text=rows[a.case]['text'];a.seed=rows[a.case]['seeds'][int(a.second)]
        if not 0<=a.seed<2**32 or not 0<len(a.text.strip())<=350:parser.error('Use a uint32 seed and 1 to 350 characters')
        engine=load_engine(a.engine)
        p,_=engine.plan(a.text,a.seed)
    if a.tone:
        if not 0<=a.layer<len(p['layers']):parser.error('No such layer in this program')
        p['layers'][a.layer]['tone']=a.tone if a.tone!='original' else None
    for link in p['links']:print(link['phrase'],link['route'],link['kind'])
    print('layers',[(q['kind'],q.get('tone')) for q in p['layers']])
    save_scene(a.out,p,engine.render(p))
if __name__=='__main__':main()
