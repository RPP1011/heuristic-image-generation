"""Draw or edit an offline scene. Retain the sibling JSON for provenance and replay."""
import argparse
from compose import *
def output(atlas,scene,path):
    path=Path(path)
    if path.suffix!='.png':raise ValueError('Use a PNG filename')
    data=encode(picture(atlas,scene))
    ids={i for layer in scene['layers'] for i in layer['images']}
    scene['credits']=[r for r in read('sources') if r['image'] in ids]
    assert len(scene['credits'])==len(ids)
    scene['license']='CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/ · COCO annotations CC BY 4.0'
    scene['changes']='Segmented, compressed, registered, warped, recolored, split and recombined.'
    scene['sha256']=sha(data)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(data)
    path.with_suffix('.json').write_text(json.dumps(scene,indent=2,ensure_ascii=False)+'\n')
    print(path,scene['sha256'],[(v['kind'],v['fraction']) for v in scene['layers']])
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('text',nargs='?')
    group.add_argument('--replay',type=Path)
    group.add_argument('--case',type=int,choices=range(96),metavar='0..95')
    ap.add_argument('--second',action='store_true')
    ap.add_argument('--seed',type=int,default=3761)
    ap.add_argument('--engine',choices=['splice','words','stage'],default='splice')
    ap.add_argument('--out',default='output.png')
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--share',type=float,help='Requested first donor fraction, .2 to .8')
    ap.add_argument('--swap',action='store_true',help='Reverse donor order')
    ap.add_argument('--tone',choices=sorted(COLORS))
    ap.add_argument('--position',nargs=2,type=float)
    ap.add_argument('--size',type=float)
    args=ap.parse_args()
    atlas=Atlas()
    if args.replay:
        scene=json.loads(args.replay.read_text())
    else:
        if args.case is not None:
            row=read('holdout')[args.case]
            args.text=row['text'];args.seed=row['seeds'][int(args.second)]
        if not 0<len(args.text.strip())<=350 or not 0<=args.seed<2**32:ap.error('Use 1–350 characters and uint32 seed')
        scene=prepare(model(),atlas,args.text,args.seed,args.engine!='splice',args.engine=='stage')
        scene.update(engine=args.engine)
    if args.swap or args.share is not None or args.tone or args.position or args.size is not None:
        if not 0<=args.layer<len(scene['layers']):ap.error('No such subject in this scene')
        p=scene['layers'][args.layer]
        if args.share is not None:
            if not .2<=args.share<=.8:ap.error('Use .2 to .8')
            p['share']=args.share
        if args.swap:
            p['donors'].reverse()
            p['images'].reverse()
        if args.tone:p['tone']=args.tone
        if args.position:
            if not all(0<=s<=1 for s in args.position):ap.error('Position must lie in unit square')
            p['x'],p['y']=args.position
        if args.size is not None:
            if not .05<=args.size<=1:ap.error('Use .05 to 1')
            p['extent']=args.size
    output(atlas,scene,args.out)
if __name__=='__main__':main()
