"""Offline CLI for editable person–object scenes."""
from pivot import *
from free import program
import argparse

def render_one(atlas,W,places,p):
    return generate(atlas,W,p,places=places)
def save_scene(p,rgb,path):
    ids={v.get('source') for v in p['layers']}
    ids.update(i for v in p['layers'] for i in v.get('images',[]))
    ids.update(p.get('context',{}).get('images',[]))
    ids.discard(None)
    p['credits']=[r for r in read('wardrobe')+read('sources') if r['image'] in ids]
    assert len(ids)==len(p['credits'])
    p['license']='COCO annotations CC BY 4.0. Adapted art CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/'
    p['changes']='Cropped, registered, deformed by joint maps, recolored, masked, inpainted and assembled.'
    raw=encode(rgb);p['sha256']=sha(raw)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw)
    path.with_suffix('.json').write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n')
    print(path,p['sha256'],p.get('role','independent subjects'))
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    inp=ap.add_mutually_exclusive_group(required=True)
    inp.add_argument('text',nargs='?')
    inp.add_argument('--replay',type=Path)
    inp.add_argument('--case',type=int)
    ap.add_argument('--set',choices=['fresh','natural','focus'],default='focus')
    ap.add_argument('--second',action='store_true')
    ap.add_argument('--seed',type=int,default=874)
    ap.add_argument('--engine',choices=['straight','stencil','apart','center','pivot','context','wash','free'],default='pivot')
    ap.add_argument('--contact',type=float)
    ap.add_argument('--mirror',action='store_true')
    ap.add_argument('--out',type=Path,default=Path('scene.png'))
    args=ap.parse_args()
    if args.out.suffix!='.png':ap.error('Choose a PNG output')
    W=Wardrobe();atlas=Atlas();places=None
    if args.replay:
        p=json.loads(args.replay.read_text())
    else:
        if args.case is not None:
            rows=read('holdout' if args.set=='fresh' else args.set)
            if not 0<=args.case<len(rows):ap.error('Case index outside prompt list')
            args.text=rows[args.case]['text'];args.seed=rows[args.case]['seeds'][int(args.second)]
        if not 0<len(args.text.strip())<=350 or not 0<=args.seed<2**32:ap.error('Use 1–350 characters and uint32 seed')
        if args.engine in ('wash','context'):places=Places()
        p,_=program(model(),atlas,W,args.text,args.seed,args.engine,places)
    if args.mirror or args.contact is not None:
        if not p['active']:ap.error('No supported interaction for this prompt')
        if args.mirror:p['flip']=not p['flip']
        if args.contact is not None:
            if p['role']=='side':ap.error('Use an action prompt to vary contact')
            if not 0<=args.contact<=1:ap.error('Contact ranges from 0 to 1')
        place(p,args.contact if args.contact is not None else p['strength'])
    if 'context' in p and places is None:places=Places()
    save_scene(p,render_one(atlas,W,places,p),args.out)
if __name__=='__main__':main()
