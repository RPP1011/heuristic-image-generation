"""First prompt from each of the first four matched pairs, original and reversed colors."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
from build import packed
import hashlib,json
from flip import METHODS

def main():
    with packed('archive') as f:
        sha={k:h for h,k in (l.decode().split() for l in f.extractfile('hashes.txt'))}
    labels={p['index']:p for p in json.loads(Path('prompts.json').read_text())}
    runs={(r['method'],r['key']):r for r in json.loads(Path('flip.json').read_text())}
    canvas=Image.new('RGB',(1696,1284),'#f9f6ef')
    draw=ImageDraw.Draw(canvas)
    def put(x,y,t,n=17,bold=False):
        font=ImageFont.truetype('DejaVuSans'+('-Bold' if bold else '')+'.ttf',n)
        draw.text((x,y),t,font=font,fill='#153b37')
    put(24,18,'Swap the colors, keep the seed',30,True)
    put(24,66,'Each pair shows the initial request on the left and the same request with red and blue exchanged on the right.',19)
    for j,name in enumerate(['Fusion','Uniform','Inlay','SANA-Sprint']):
        put(24+417*j,112,name,20,True)
    for row,i in enumerate([0,2,4,6]):
        y=160+row*271
        key=f'{i:02d}-0'
        put(24,y,labels[i]['text']+'     /     Seed '+str(labels[i]['seeds'][0]),18)
        for j,m in enumerate(METHODS):
            rel=f'{m}/{key}.png'
            for side,base in enumerate(['out','flip/out']):
                f=Path(base)/rel
                expected=runs[m,key]['hash'] if side else sha[rel]
                assert hashlib.sha256(f.read_bytes()).hexdigest()==expected
                with Image.open(f) as im:
                    canvas.paste(im.convert('RGB').resize((199,199),Image.Resampling.LANCZOS),(24+j*417+side*202,y+36))
    put(24,1244,'First four noun pairs   /   Original outputs at 1024 px   /   CC BY 2.0 photo credits in the Fusion source manifest',15)
    canvas.save('reversal.jpg',quality=88)
if __name__=='__main__':main()
