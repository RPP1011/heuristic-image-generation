"""One scene for each of the eight tested props. First context and first seed."""
from PIL import Image,ImageFont,ImageDraw
from plan import *
def make():
    sheet=Image.new('RGB',(1232,8*276+86),'#f6f4ed')
    def label(x,y,t,n):
        ImageDraw.Draw(sheet).text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',n),fill='#173636')
    for col,arm in enumerate(['straight','stencil','pivot','free','reference']):
        label(16+col*242,10,arm.title() if col<4 else 'SANA-Sprint',21)
        hashes=read(('extra/' if arm=='free' else '')+'focus_hashes')[arm]
        for j,r in enumerate(read('focus')[::12]):
            k=f"{r['index']:02d}-0"
            path=Path('focus',arm,k+'.png')
            assert sha(path.read_bytes())==hashes[k][0]
            if col==0:label(16,j*276+49,r['text'],15)
            with Image.open(path) as im:sheet.paste(im.resize((232,232),Image.Resampling.LANCZOS),(16+col*242,j*276+75))
    label(16,sheet.height-32,'First seed · COCO CC BY 4.0 · Adapted photos CC BY-SA 2.0 · Credits in README',14)
    sheet.save('compare.jpg',quality=87)
    print('COMPARED')
if __name__=='__main__':make()
