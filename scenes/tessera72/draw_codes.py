"""Generate a scene from coupled or independent learned control values."""
from argparse import ArgumentParser
from pathlib import Path
from coupling import Coupled
from draw import embed,export
from plan import read

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    arg=ap.add_mutually_exclusive_group(required=True)
    arg.add_argument('text',nargs='?')
    arg.add_argument('--case',type=int)
    ap.add_argument('--group',choices=['natural','fresh'],default='natural')
    ap.add_argument('--second',action='store_true')
    ap.add_argument('--seed',type=int,default=27)
    ap.add_argument('--method',choices=['independent','coupled'],default='coupled')
    ap.add_argument('--out',type=Path,default=Path('scene.png'))
    a=ap.parse_args()
    if a.case is not None:
        ps=read('natural' if a.group=='natural' else 'holdout')
        if not 0<=a.case<len(ps):ap.error('Invalid case')
        a.text=ps[a.case]['text'];a.seed=ps[a.case]['seeds'][int(a.second)]
    if not 0<=a.seed<2**32 or not 0<len(a.text.strip())<=350:ap.error('Check seed or prompt length')
    if a.out.suffix!='.png':ap.error('Choose a PNG output')
    e=Coupled(a.method)
    export(a.out,embed(e,e.plan(a.text,a.seed)))
