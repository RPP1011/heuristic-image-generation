"""Render from a sentence, or replay a saved plan entirely from cached photos."""
from weave import *
from acquire import fetch,select
import argparse
def bank_rows():
    if Path('bank.json').is_file():raw=Path('bank.json').read_bytes()
    else:
        with zipfile.ZipFile('bank.zip') as z:raw=z.read('bank.json')
    assert sha(raw)=='707750c89fc772089d08bccca04f7eced66cbc73faed0d4411cf2d4be8f01fe2'
    return json.loads(raw)
def prompt_plan(text,seed,kind):
    rows=bank_rows()
    slate=Index(rows).rank(text,kind=='phrase')
    candidates,credits=select([{kind:slate}],rows)
    picks=choose(candidates[0][kind],seed)
    ids=[p['image'] for p in picks]
    return dict(text=text,seed=seed,policy=kind,sources=picks,
                credits=[c for c in credits if c['image'] in ids])
def fixed_plan(index,j,kind):
    p=read('holdout')[index]
    seed=p['seeds'][j]
    picks=choose(read('picks')[index][kind],seed)
    ids=[r['image'] for r in picks]
    credits=[c for c in read('credits') if c['image'] in ids]
    return dict(text=p['text'],seed=seed,policy=kind,sources=picks,credits=credits)
def render(plan,out,budget,color,strength,studio=False,offline=False):
    ids=[p['image'] for p in plan['sources']]
    assert len(ids)==len(set(ids))==3
    assert set(ids)=={r['image'] for r in plan['credits']}
    if not offline:fetch(plan['credits'],True)
    for c in plan['credits']:assert sha(filename(c['image']).read_bytes())==c['sha256']
    seed=plan['seed']
    mode=plan.get('mode','weave')
    if mode=='weave':data,levels=synthesize(ids,seed,budget,strength,color,True)
    else:
        import relay,cut
        if 'masks' not in plan:
            db=relay.database() if Path('masks.json').exists() else {}
            if not all(str(i) in db for i in ids):db=relay.fit(set(ids))
            plan['masks']={str(i):db[str(i)] for i in ids}
        relay.database=lambda:plan['masks']
        if mode=='cut':
            view,note=cut.find(ids,seed,plan['text'])
            note['textures']=[3-note['left']-note['right'],max(note['left'],note['right'])]
            donors=[image(ids[z]) for z in note['textures']]
        else:view,donors,note=relay.blend(ids,seed,plan['text'])
        data,bands=decode(view,donors,seed,strength,color,True)
        levels=[note,*bands]
    payload=encode(data)
    plan.update(resolution=budget,color=color,detail=strength,levels=levels,sha256=sha(payload),
                changes='Cropped, resampled, quantized, warped, recolored and combined across frequency bands.',
                license='CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/')
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_bytes(payload)
    out.with_suffix('.json').write_text(json.dumps(plan,separators=(',',':'))+'\n')
    if studio:
        from studio import make
        make(plan,out)
    print(plan['text'],ids,plan['sha256'])
    if not plan['sources'][0]['matches']:print('Warning: no caption term matched. The fallback pool is unrelated.')
def main():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('text',nargs='?')
    group.add_argument('--case',type=int,choices=range(96),metavar='0..95')
    group.add_argument('--replay',type=Path)
    parser.add_argument('--seed',type=int,default=721)
    parser.add_argument('--second',action='store_true')
    parser.add_argument('--policy',choices=['bag','phrase'],default='phrase')
    parser.add_argument('--budget',type=int,choices=[32,64,128,256])
    parser.add_argument('--detail',type=float)
    parser.add_argument('--color',type=float)
    parser.add_argument('--out',type=Path,default=Path('scene.png'))
    parser.add_argument('--mode',choices=['weave','relay','cut'])
    parser.add_argument('--studio',action='store_true')
    parser.add_argument('--offline',action='store_true')
    a=parser.parse_args()
    if a.out.suffix!='.png' or not 0<=a.seed<2**32:parser.error('Use a PNG and uint32 seed')
    if a.replay:plan=json.loads(a.replay.read_text())
    elif a.case is not None:plan=fixed_plan(a.case,int(a.second),a.policy)
    else:
        if a.offline:parser.error('Offline mode requires --case or --replay')
        if not a.text.strip() or len(a.text)>350:parser.error('Use 1–350 characters')
        plan=prompt_plan(a.text,a.seed,a.policy)
    mode=a.mode or plan.get('mode','weave')
    if mode not in ('weave','relay','cut'):parser.error('Unknown mode')
    if a.mode and a.mode!=plan.get('mode','weave'):
        plan.pop('color',None)
        plan.pop('resolution',None)
    if mode!='weave' and (a.budget or a.studio):parser.error('Studio and budget controls require Weave mode')
    plan['mode']=mode
    if mode!='weave':plan['resolution']=256 if mode=='cut' else 128
    color=a.color if a.color is not None else plan.get('color',.17 if mode=='cut' else .32)
    strength=a.detail if a.detail is not None else plan.get('detail',1.)
    if not 0<=color<=1 or not 0<=strength<=2:parser.error('Use 0–1 color and 0–2 detail')
    render(plan,a.out,a.budget or plan.get('resolution',128),color,strength,a.studio,a.offline)
if __name__=='__main__':main()
