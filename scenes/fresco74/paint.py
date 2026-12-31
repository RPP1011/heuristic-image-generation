"""Portable paint program. Replay requires just this file, NumPy and OpenCV."""
import json,argparse,hashlib
from pathlib import Path
import numpy as np
import cv2 as cv
cv.setNumThreads(1)

def render(rows,levels=5,width=1.,angle=0,mono=False):
    canvas=np.full((1024,1024,3),(202,224,242),np.uint8)
    for level,strokes in enumerate(rows[:levels]):
        for x,y,a,b,theta,B,G,R in strokes:
            if mono:
                gray=round(.114*B+.587*G+.299*R)
                B=G=R=gray
            cv.ellipse(canvas,(x,y),(a,max(1,round(width*b))),theta+angle,0,360,(B,G,R),-1,cv.LINE_AA,shift=2)
    return canvas

def png(im):
    return cv.imencode('.png',im,[cv.IMWRITE_PNG_COMPRESSION,1])[1].tobytes()

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('program',type=Path)
    a.add_argument('--out',type=Path,default=Path('painting.png'))
    a.add_argument('--levels',type=int,choices=range(1,6),default=5)
    a.add_argument('--angle',type=int,default=0,help='Rotate each stroke about its own center, in degrees')
    a.add_argument('--width',type=float,default=1.,help='Multiplier for the minor radius')
    a.add_argument('--mono',action='store_true')
    opt=a.parse_args()
    if not .1<=opt.width<=4:a.error('Choose width from 0.1 to 4')
    if opt.program.resolve()==opt.out.resolve() or opt.out.suffix!='.png':a.error('Choose a PNG output')
    data=json.loads(opt.program.read_text())
    im=render(data['levels'],opt.levels,opt.width,opt.angle,opt.mono)
    h=hashlib.sha256(im.tobytes()).hexdigest()
    print(data['text'],[len(x) for x in data['levels']],h,'original' if h==data['pixels'] else 'edited')
    opt.out.write_bytes(png(im))
if __name__=='__main__':main()
