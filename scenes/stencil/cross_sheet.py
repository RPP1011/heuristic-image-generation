"""First seed at fixed intervals. All 288 additional renders verified against their digests."""
from plan import *
from PIL import Image, ImageDraw, ImageFont
import io
def main():
    names=['Independent','Posed','Independent + setting','Posed + setting','SANA-Sprint']
    canvas=Image.new('RGB',(1200,2210),'#f6f4ed')
    pen=ImageDraw.Draw(canvas)
    def text(x,y,s,n):pen.text((x,y),s,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#173636')
    for j,n in enumerate(names):text(14+236*j,12,n,16)
    for g in ('fresh','natural'):
        h=read('extra/'+g+'_hashes')['combined']
        for k,v in h.items():assert sha(Path('extra',g,'combined',k+'.png').read_bytes())==v[0]
    for i,r in enumerate(read('natural')[::6]):
        k=f"{r['index']:02d}-0"
        y=50+i*265
        text(14,y,r['text'][:130],14)
        for j,m in enumerate(['straight','stencil','combined','context','reference']):
            f=Path('extra' if m=='combined' else '.','natural',m,k+'.png')
            canvas.paste(Image.open(f).resize((224,224),Image.Resampling.LANCZOS),(14+236*j,y+26))
    text(14,2170,'COCO CC BY 4.0 · BY / BY-SA 2.0 photographs · Source links in wardrobe.json and ../motif/sources.json',14)
    canvas.save('cross.jpg',quality=84)
    print('VERIFIED')
if __name__=='__main__':main()
