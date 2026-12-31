"""Offline text-to-image CLI and scene program replay. Python, NumPy, OpenCV only."""
import argparse
from press import *
from plan import read,sha
def program(db,archive,text,seed,engine):
    scene=make_program(db,text,seed)
    if engine=='press':scene=outline_program(archive,scene)
    scene['engine']=engine
    return scene
def picture(db,archive,p):
    if p['engine']=='press':return encode(render_press(db,archive,p))
    return encode(render(db,p))
def provenance(db,p):
    catalog=read('selected')
    ids=read('contributors')
    chosen=set()
    for layer in p['layers']:
        row=db['classes'][layer['kind']][layer['view']]
        assert row['ids']==catalog[layer['kind']][layer['view']]
        chosen.update(ids[str(k)] for k in row['ids'])
    return [v for v in read('sources') if v['image'] in chosen]
def write(db,archive,p,path):
    raw=picture(db,archive,p)
    p['sha256']=sha(raw)
    p['credits']=provenance(db,p)
    p['changes']='Cropped, registered and fitted. Shapes sampled or converted to contour levels, transformed and printed.'
    p['license']='Adaptations CC BY-SA 2.0 https://creativecommons.org/licenses/by-sa/2.0/ · COCO annotations CC BY 4.0'
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_bytes(raw)
    path.with_suffix('.json').write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n')
    print(path,p['sha256'],p['setting'],[x['kind'] for x in p['layers']])
def main():
    ap=argparse.ArgumentParser()
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('text',nargs='?')
    group.add_argument('--replay',type=Path)
    ap.add_argument('--engine',choices=['motif','press'],default='press')
    ap.add_argument('--out',type=Path,default=Path('print.png'))
    ap.add_argument('--seed',type=int,default=874)
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--tone',choices=sorted(COLORS))
    ap.add_argument('--position',type=float,nargs=2,metavar=('X','Y'))
    ap.add_argument('--shape',type=float,nargs=3,metavar=('A','B','C'))
    ap.add_argument('--size',type=float)
    ap.add_argument('--flip',action='store_true')
    ap.add_argument('--setting',choices=['field','sky','town','coast','snow','home','paper'])
    a=ap.parse_args()
    if a.out.suffix!='.png' or not 0<=a.seed<2**32:ap.error('Use a PNG path and uint32 seed')
    db=model()
    state=json.loads(a.replay.read_text()) if a.replay else None
    engine=state['engine'] if state else a.engine
    archive=get_db() if engine=='press' else None
    if state is None:
        if not 0<len(a.text.strip())<=350:ap.error('Use 1–350 characters')
        state=program(db,archive,a.text,a.seed,engine)
    if a.setting:state['setting']=a.setting
    if a.tone or a.position or a.size is not None or a.flip or a.shape:
        if not 0<=a.layer<len(state['layers']):ap.error('No such layer, use a subject from the catalogue')
        p=state['layers'][a.layer]
        if a.position:
            if not all(0<=v<=1 for v in a.position):ap.error('Position must lie in the unit square')
            p['x'],p['y']=a.position
        if a.tone:p['tone']=a.tone
        if a.size is not None:
            if not .05<=a.size<=1:ap.error('Use size .05–1')
            p['extent']=a.size
        if a.flip:p['mirror']=not p['mirror']
        if a.shape:
            if not all(-2<=v<=2 for v in a.shape):ap.error('Shape controls range from -2 to +2')
            p['shape']=a.shape
    write(db,archive,state,a.out)
if __name__=='__main__':main()
