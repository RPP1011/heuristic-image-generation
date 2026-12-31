"""Show real caption bindings, including false activations, on the natural slice."""
from pathlib import Path
import hashlib,sys
from report import read
from relations import SUPPORT

def main(draw):
    src=read('natural')
    h=read('natural_hashes')
    active=[i for i in range(48) if h['perch'][f'{i:02d}-0'][1]]
    assert all(h['perch'][f'{i:02d}-0'][1]==h['perch'][f'{i:02d}-1'][1] for i in range(48))
    print('activated on support phrases',len(set(SUPPORT)&set(active)),'of',len(SUPPORT))
    print('other activations',sorted(set(active)-set(SUPPORT)),'of',48-len(SUPPORT))
    if not draw:return
    from PIL import Image,ImageDraw,ImageFont
    paper=Image.new('RGB',(1100,2064),'#f6f4ed')
    d=ImageDraw.Draw(paper)
    def label(x,y,t,s=18):
        d.text((x,y),t,font=ImageFont.truetype('DejaVuSans-Bold.ttf',s),fill='#163e3c')
    for j,n in enumerate(['Clarity','Perch','SANA-Sprint']):label(20+j*357,14,n,22)
    for row,i in enumerate([4,5,10,11,27]):
        k=f'{i:02d}-0'
        y=62+390*row
        label(20,y,src[i]['text'])
        label(866,y,'Support' if i in SUPPORT else 'False activation',16)
        for j,m in enumerate(['off','perch','reference']):
            path=Path('natural',m,k+'.png')
            assert hashlib.sha256(path.read_bytes()).hexdigest()==h[m][k][0]
            with Image.open(path) as im:paper.paste(im.convert('RGB').resize((344,344),Image.Resampling.LANCZOS),(20+j*357,y+32))
    label(20,2026,'First seeds · COCO and Quick, Draw! CC BY 4.0 · Photos CC BY 2.0 · See gallery for credits',16)
    paper.save('natural.jpg',quality=82)
if __name__=='__main__':main('--draw' in sys.argv)
