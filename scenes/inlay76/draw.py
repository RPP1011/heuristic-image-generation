"""Render, inspect, edit and replay one isolated object on transparent paper."""
from pieces import compile_object,programs,decode,cv
from pathlib import Path
import argparse,json
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',nargs='?')
    p.add_argument('--list',action='store_true')
    p.add_argument('--seed',type=int,default=76)
    p.add_argument('--method',choices=['inlay','cross','blocks'],default='inlay')
    p.add_argument('--replay',type=Path)
    p.add_argument('--part',type=int,default=0)
    p.add_argument('--move',nargs=2,type=int,metavar=('DX','DY'))
    p.add_argument('--hide',action='store_true')
    p.add_argument('--color',help='RGB hex, e.g. e57a31')
    p.add_argument('--shape',type=int,help='0 to 1023, removes any secondary mask on this part')
    p.add_argument('--out',type=Path,default=Path('drawing.png'))
    a=p.parse_args()
    if a.list:
        print(*sorted(programs()),sep='\n');return
    if a.replay:op=json.loads(a.replay.read_text())
    elif a.name in programs():op=compile_object(a.name,a.method,a.seed)
    else:p.error('Specify an exact subject from --list or use --replay')
    if not 0<=a.part<len(op['pieces']):p.error('Part index out of range')
    t=op['pieces'][a.part]
    if a.move:
        for j,d in enumerate(a.move):t[j]=min(144-t[j+2],max(0,t[j]+d))
    if a.hide:t[2]=0
    if a.shape is not None:
        if not 0<=a.shape<1024:p.error('Invalid shape')
        t[7]=a.shape
        op['pairs']=[q for q in op['pairs'] if q[0]!=a.part]
    if a.color:
        try:color=bytes.fromhex(a.color.lstrip('#'))
        except ValueError:p.error('Expected hexadecimal RGB')
        if len(color)!=3:p.error('Expected six hexadecimal digits')
        t[4:7]=list(color[::-1])
    for i,row in enumerate(op['pieces']):print(i,*row)
    if a.out.suffix.lower()!='.png':p.error('Use a PNG output')
    a.out.write_bytes(cv.imencode('.png',decode(op))[1].tobytes())
    a.out.with_suffix('.json').write_text(json.dumps(op,indent=1)+'\n')
if __name__=='__main__':main()
