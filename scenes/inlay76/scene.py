"""Generate a benchmark-size scene and save the editable program alongside it."""
from inlay import METHODS,Inlay
from plan import read,sha
from stream import encode
from pathlib import Path
import argparse,json,numpy as np
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('text',nargs='?')
    p.add_argument('--method',choices=METHODS+['reflow','pair'],default='inlay')
    p.add_argument('--case',type=int)
    p.add_argument('--group',choices=['fresh','natural','confirm'],default='natural')
    p.add_argument('--second',action='store_true')
    p.add_argument('--seed',type=int)
    p.add_argument('--out',type=Path,default=Path('scene.png'))
    a=p.parse_args()
    if a.case is not None:
        row=read(a.group if a.group!='fresh' else 'holdout')[a.case]
        text=row['text'];seed=row['seeds'][int(a.second)]
    elif a.text:text=a.text;seed=76
    else:p.error('Provide a prompt or --case')
    if a.seed is not None:seed=a.seed
    from route import Route
    e=Inlay(a.method) if a.method in METHODS else Route(a.method)
    plan=e.plan(text,seed)
    buf=encode(e.render(plan))
    ids={i for l in plan['layers'] if 'figure' not in l for i in l['images']}
    credits=[r for r in read('sources')+read('extra_sources') if r['image'] in ids]
    if a.out.suffix.lower()!='.png':p.error('Use a PNG output')
    a.out.write_bytes(buf)
    a.out.with_suffix('.json').write_text(json.dumps(dict(text=text,sha256=sha(buf),plan=plan,credits=credits),
        indent=1,default=lambda x:x.tolist() if isinstance(x,(np.ndarray,np.generic)) else str(x))+'\n')
    print(a.out,sha(buf),text)
if __name__=='__main__':main()
