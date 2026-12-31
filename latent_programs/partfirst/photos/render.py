"""Use the scene renderer for every raster. Pillow only arranges and labels."""
import hashlib
import json
import subprocess
import time

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from .data import SIZE, WORDS, OUT


def renders():
    data=subprocess.check_output(["node","partfirst/photos/render.mjs"])
    return np.frombuffer(data,"uint8").reshape(len(WORDS),4,SIZE,SIZE,4)


def montage(images,title,path):
    font=ImageFont.truetype("../docs/fonts/OpenSans-Regular.ttf",15)
    head=ImageFont.truetype("../docs/fonts/OpenSans-Bold.ttf",24)
    board=Image.new("RGB",(8*(SIZE+12)+12,10*(SIZE+38)+66),"#fffdf8")
    draw=ImageDraw.Draw(board)
    draw.text((16,12),title,fill="#1d3144",font=head)
    for i,(w,img) in enumerate(zip(WORDS,images,strict=True)):
        x=12+i%8*(SIZE+12)
        y=52+i//8*(SIZE+38)
        board.paste(Image.fromarray(img[:,:,:3]),(x,y))
        draw.text((x+SIZE//2,y+SIZE+2),w,fill="#192c3d" if i<64 else "#925230",
                  font=font,anchor="mt")
    board.save(path)


if __name__=="__main__":
    start=time.monotonic()
    images=renders()
    montage(images[:,0],"Region correspondence before pooling",OUT/"gallery.png")
    montage(images[:,1],"Average support and color before segmentation",OUT/"average.png")
    montage(images[:,2],"Chosen pose without pooling",OUT/"alone.png")
    montage(images[:,3],"Only regions matched across photos",OUT/"repeated.png")
    print("render seconds",round(time.monotonic()-start,2))
