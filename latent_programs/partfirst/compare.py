"""Arrange the exact renders from the recognition check, without image corrections."""
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .plates import OUT, CACHE, WORDS

EXAMPLES=["alarm clock","ambulance","bee","cactus","crab","headphones","piano"]
ROWS=[("average","Average first"),("unaligned","No alignment"),("consensus","Nine drawings"),
      ("pixels","One layout"),("strokes","Pen strokes")]


def font(size, bold=True):
    face="Bold" if bold else "Regular"
    return ImageFont.truetype("../docs/fonts/OpenSans-"+face+".ttf",size)


def main():
    sheet=Image.new("RGB",(1128,812),"#f0f4f1")
    pen=ImageDraw.Draw(sheet)
    pen.text((22,18),"How much shape survives?",font=font(25),fill="#173a40")
    pen.text((22,57),"Seven examples from the 52 subjects reserved for testing. Each column uses the same 48 training drawings.",
             font=font(16,False),fill="#445d5d")
    with np.load(CACHE/"renders.npz") as data:
        for j,w in enumerate(EXAMPLES):
            x=160+137*j
            pen.text((x+64,99),w,font=font(15),fill="#173a40",anchor="mm")
            for i,(key,label) in enumerate(ROWS):
                y=117+137*i
                if not j:
                    pen.text((18,y+64),label,font=font(15),fill="#15655c" if key=="consensus" else "#173a40",anchor="lm")
                sheet.paste(Image.fromarray(data[key][WORDS.index(w)]),(x,y))
    sheet.save(OUT/"comparison.png")


if __name__=="__main__":
    main()
