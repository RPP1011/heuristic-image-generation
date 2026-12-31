"""Unlabelled first-seed spatial review. No ranking or example selection by scores."""
from pathlib import Path
import random,json,sys,zipfile
from collections import Counter
methods=['glaze','align','catalog','inlay','reference']
def cases():
    rng=random.Random(76717)
    for i in range(48):
        names=methods.copy();rng.shuffle(names)
        yield i,names
def render():
    from PIL import Image,ImageDraw,ImageFont
    from plan import read,sha
    prompts=read('natural')
    h=read('natural_hashes')
    font=ImageFont.truetype('DejaVuSans-Bold.ttf',16)
    with zipfile.ZipFile('review.zip','w') as z:
        for i,order in cases():
            if i%8==0:
                out=Image.new('RGB',(1040,1824),'#f6f4ed')
                draw=ImageDraw.Draw(out)
            y=i%8*225
            draw.text((12,y+2),str(i)+'   '+prompts[i]['text'],font=font,fill='#143534')
            k=f'{i:02d}-0'
            for j,m in enumerate(order):
                f=Path('natural',m,k+'.png')
                assert sha(f.read_bytes())==h[m][k][0]
                with Image.open(f) as im:out.paste(im.resize((192,192),Image.Resampling.LANCZOS),(10+j*207,y+26))
            if i%8==7:
                f='panel'+str(i//8)+'.jpg'
                draw.text((12,1799),'Seed A · Illustration and photo attribution in natural.zip and NOTICES.txt',font=font,fill='#143534')
                out.save(f,quality=90)
                z.writestr(zipfile.ZipInfo(f),Path(f).read_bytes())
def report():
    ratings=Path('ratings.txt').read_text().split()
    assert len(ratings)==48
    scores={m:Counter() for m in methods}
    groups={m:{} for m in methods}
    for i,order in cases():
        assert len(ratings[i])==5 and set(ratings[i])<=set('MCU')
        for m,r in zip(order,ratings[i]):
            scores[m][r]+=1;groups[m][i]=r
    print(scores)
    Path('review.json').write_text(json.dumps(dict(scores=scores,rows=groups),indent=1)+'\n')
if __name__=='__main__':
    if '--report' in sys.argv:report()
    else:render()
