"""Render one caption using the fitted training index. All downloads are training data."""
import argparse
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
from common import cv, write
from bank import BANK, download
from plan import Planner
from paint import render


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('caption')
    parser.add_argument('--output',type=Path,default=Path('sample.png'))
    parser.add_argument('--seed',type=int,default=83921)
    parser.add_argument('--mode',choices=['context','matched','texture'],default='context')
    parser.add_argument('--offline',action='store_true')
    args = parser.parse_args()
    planner = Planner()
    try:
        plan = planner.plan(args.caption, args.seed)
    except ValueError as e:
        parser.error(str(e))
    ids = plan['backgrounds']+[o['source'] for o in plan['foreground']]
    plan['attribution'] = {i:{k:planner.records[i][k] for k in ('image','source','license')} for i in ids}
    BANK.mkdir(exist_ok=True)
    if not args.offline:
        for i in ids:
            download(planner.records[i])
    synth = None
    if args.mode == 'texture':
        from texture import Detail
        synth = Detail({planner.records[i]['image'] for i in ids})
    img, trace = render(planner.records,plan,studio=args.mode=='matched',synth=synth)
    if synth:
        trace['texture_images'] = {name:[synth.bank.records[i]['image'] for i in used]
                                   for name,used in synth.ids.items()}
    if not cv.imwrite(str(args.output),img):
        raise IOError(args.output)
    write(str(args.output)+'.json',dict(plan=plan,trace=trace,mode=args.mode))
    print(plan['scene'])


if __name__=='__main__':
    main()
